"""Fetch a URL and return its text body (http and https only)."""

from __future__ import annotations

import urllib.error
import urllib.request

MAX_CHARS = 20000


def fetch_url(url: str, max_chars: int = MAX_CHARS) -> str:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("url must start with http:// or https://")
    request = urllib.request.Request(url, headers={"User-Agent": "Helix/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read(100000)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"HTTP {exc.code} {exc.reason}")
    except urllib.error.URLError as exc:
        raise ValueError(f"network error: {exc.reason}")
    text = body.decode("utf-8", "replace")
    if len(text) > max_chars:
        text = text[:max_chars] + (
            f"\n[truncated: {len(text) - max_chars} more characters]"
        )
    return f"content-type: {content_type}\n\n{text}"
