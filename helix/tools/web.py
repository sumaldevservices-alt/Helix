"""Fetch a URL or search the web (http and https only)."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Dict, List, Optional

MAX_CHARS = 20000
SEARCH_URL = "https://html.duckduckgo.com/html/"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) Helix/1.0"


def _decode(value: str) -> str:
    return (
        value.replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
    )


def _clean_url(href: str) -> str:
    """Resolve DuckDuckGo redirect links to the real destination."""
    href = _decode((href or "").strip())
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if parsed.path.startswith("/l/"):
        params = urllib.parse.parse_qs(parsed.query)
        target = (params.get("uddg") or [""])[0]
        if target:
            return target
    return href


class _DuckDuckGoParser(HTMLParser):
    """Collect ``result__a`` anchors and ``result__snippet`` text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._mode: Optional[str] = None
        self._buffer: List[str] = []
        self._href = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = {name: value or "" for name, value in attrs}
        classes = attributes.get("class", "").split()
        if tag == "a" and "result__a" in classes:
            self._mode = "title"
            self._buffer = []
            self._href = attributes.get("href", "")
        elif "result__snippet" in classes:
            self._mode = "snippet"
            self._buffer = []

    def handle_data(self, data: str) -> None:
        if self._mode:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._mode == "title" and tag == "a":
            title = " ".join("".join(self._buffer).split())
            url = _clean_url(self._href)
            if title and url.startswith(("http://", "https://")):
                self.results.append({"title": title, "url": url, "snippet": ""})
            self._mode = None
        elif self._mode == "snippet" and tag in ("a", "div", "span", "td"):
            snippet = " ".join("".join(self._buffer).split())
            if self.results:
                self.results[-1]["snippet"] = snippet
            self._mode = None


def parse_results(html: str) -> List[Dict[str, str]]:
    parser = _DuckDuckGoParser()
    parser.feed(html)
    parser.close()
    return parser.results


def search_web(query: str, max_results: int = 5) -> str:
    """Search DuckDuckGo (HTML endpoint) and return titles, URLs and snippets."""
    query = " ".join((query or "").split())
    if not query:
        raise ValueError("query must not be empty")
    max_results = max(1, min(int(max_results), 10))
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    request = urllib.request.Request(
        SEARCH_URL,
        data=data,
        method="POST",
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            html = response.read(500000).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise ValueError(f"search failed: HTTP {exc.code} {exc.reason}")
    except urllib.error.URLError as exc:
        raise ValueError(f"search failed: network error: {exc.reason}")
    results = parse_results(html)[:max_results]
    if not results:
        return f"no web results for {query!r}"
    lines = []
    for index, result in enumerate(results, 1):
        lines.append(f"{index}. {result['title']}\n   {result['url']}")
        if result.get("snippet"):
            lines.append(f"   {result['snippet']}")
    return "\n".join(lines)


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
