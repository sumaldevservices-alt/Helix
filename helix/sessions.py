"""Session store: save, load, list and export conversations as JSON."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from helix.providers.base import ImageData, Message, ToolCall

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _snippet(text: str, terms: List[str], width: int = 120) -> str:
    """Return a one-line excerpt around the first matching term."""
    lower = text.lower()
    positions = [lower.find(term) for term in terms if lower.find(term) >= 0]
    index = min(positions) if positions else 0
    start = max(0, index - 40)
    end = min(len(text), start + width)
    piece = " ".join(text[start:end].split())
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{piece}{suffix}"


class SessionError(Exception):
    """Raised for invalid, missing or unreadable sessions."""


def message_to_dict(message: Message) -> Dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ],
        "tool_results": list(message.tool_results),
        "images": [
            {"media_type": image.media_type, "data": image.data}
            for image in message.images
        ],
    }


def message_from_dict(data: Dict[str, Any]) -> Message:
    tool_calls = [
        ToolCall(
            id=str(call.get("id", "")),
            name=str(call.get("name", "")),
            arguments=call.get("arguments")
            if isinstance(call.get("arguments"), dict)
            else {},
        )
        for call in data.get("tool_calls") or []
        if isinstance(call, dict)
    ]
    results = [r for r in data.get("tool_results") or [] if isinstance(r, dict)]
    images = [
        ImageData(
            media_type=str(image.get("media_type", "")),
            data=str(image.get("data", "")),
        )
        for image in data.get("images") or []
        if isinstance(image, dict)
    ]
    return Message(
        role=str(data.get("role", "user")),
        content=str(data.get("content", "")),
        tool_calls=tool_calls,
        tool_results=results,
        images=images,
    )


class SessionStore:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def _path(self, name: str) -> Path:
        if not NAME_RE.match(name or ""):
            raise SessionError(
                "session name must be 1-64 characters: A-Z, a-z, 0-9, ., _, -"
            )
        return self.folder / f"{name}.json"

    def exists(self, name: str) -> bool:
        try:
            return self._path(name).exists()
        except SessionError:
            return False

    def save(
        self,
        name: str,
        messages: List[Message],
        meta: Optional[Dict[str, Any]] = None,
    ) -> Path:
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": name,
            "saved_at": int(time.time()),
            "meta": meta or {},
            "messages": [message_to_dict(m) for m in messages],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        return path

    def load(self, name: str) -> Dict[str, Any]:
        path = self._path(name)
        if not path.exists():
            raise SessionError(f"no such session: {name}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise SessionError(f"could not read session {name}: {exc}")
        if not isinstance(data, dict):
            raise SessionError(f"session {name} is not a JSON object")
        data["messages"] = [
            message_from_dict(item)
            for item in data.get("messages") or []
            if isinstance(item, dict)
        ]
        return data

    def list(self) -> List[Dict[str, Any]]:
        if not self.folder.exists():
            return []
        rows = []
        for path in sorted(self.folder.glob("*.json")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            rows.append(
                {
                    "name": data.get("name") or path.stem,
                    "saved_at": int(data.get("saved_at") or 0),
                    "messages": len(data.get("messages") or []),
                    "provider": meta.get("provider", ""),
                    "model": meta.get("model", ""),
                }
            )
        rows.sort(key=lambda row: row["saved_at"], reverse=True)
        return rows

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if not path.exists():
            raise SessionError(f"no such session: {name}")
        path.unlink()
        return True

    def latest(self) -> Optional[str]:
        rows = self.list()
        return rows[0]["name"] if rows else None

    def search(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Search every saved session for matching messages.

        Returns hits ordered by relevance (phrase and term matches) and recency:
        ``{"session", "message_index", "role", "snippet", "score", "saved_at",
        "provider", "model"}``.
        """
        query = " ".join((query or "").split())
        if not query or not self.folder.exists():
            return []
        phrase = query.lower()
        terms = [
            term for term in re.findall(r"[a-z0-9_]+", phrase) if len(term) > 1
        ] or [phrase]
        hits: List[Dict[str, Any]] = []
        for path in sorted(self.folder.glob("*.json")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            name = str(data.get("name") or path.stem)
            saved_at = int(data.get("saved_at") or 0)
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            for index, item in enumerate(data.get("messages") or []):
                if not isinstance(item, dict):
                    continue
                parts = [str(item.get("content") or "")]
                for result in item.get("tool_results") or []:
                    if isinstance(result, dict):
                        parts.append(str(result.get("content") or ""))
                text = "\n".join(part for part in parts if part)
                lower = text.lower()
                matched = [term for term in terms if term in lower]
                if not matched:
                    continue
                score = len(matched) * 2
                if phrase in lower:
                    score += 4
                score += min(lower.count(matched[0]), 3)
                role = str(item.get("role") or "")
                if item.get("tool_results") and not item.get("content"):
                    role = "tool"
                hits.append(
                    {
                        "session": name,
                        "message_index": index,
                        "role": role,
                        "snippet": _snippet(text, matched),
                        "score": score,
                        "saved_at": saved_at,
                        "provider": str(meta.get("provider") or ""),
                        "model": str(meta.get("model") or ""),
                    }
                )
        hits.sort(key=lambda hit: (-hit["score"], -hit["saved_at"], hit["message_index"]))
        return hits[: max(1, int(limit))]

    def export_text(self, name: str) -> str:
        data = self.load(name)
        payload = {
            "name": data.get("name", name),
            "saved_at": data.get("saved_at"),
            "meta": data.get("meta") or {},
            "messages": [message_to_dict(m) for m in data["messages"]],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)
