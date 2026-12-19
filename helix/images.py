"""Helpers for loading local images as provider-ready message attachments."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Iterable, List

from helix.providers.base import ImageData

SUPPORTED_IMAGE_TYPES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
MAX_IMAGE_BYTES = 7 * 1024 * 1024


def load_image(path: str) -> ImageData:
    """Read one supported image and encode it for the provider APIs."""
    source = Path(path).expanduser()
    media_type = SUPPORTED_IMAGE_TYPES.get(source.suffix.lower())
    if media_type is None:
        supported = ", ".join(SUPPORTED_IMAGE_TYPES)
        raise ValueError(f"unsupported image type for {source}; use one of: {supported}")
    limit_mb = MAX_IMAGE_BYTES // (1024 * 1024)
    try:
        if source.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"image is too large: {source} exceeds {limit_mb} MiB")
        content = source.read_bytes()
    except OSError as exc:
        raise ValueError(f"could not read image {source}: {exc}")
    if not content:
        raise ValueError(f"image is empty: {source}")
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError(f"image is too large: {source} exceeds {limit_mb} MiB")
    return ImageData(media_type, base64.b64encode(content).decode("ascii"))


def load_images(paths: Iterable[str]) -> List[ImageData]:
    """Load multiple image paths, preserving their command-line order."""
    return [load_image(path) for path in paths]
