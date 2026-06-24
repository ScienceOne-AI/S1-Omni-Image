"""Convert between OpenAI message format and the model's internal format."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

from PIL import Image

from .schemas import Message


def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image as a ``data:image/png;base64,...`` URL."""
    buf = BytesIO()
    image.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def base64_to_image(data_url: str) -> Image.Image:
    """Decode a ``data:image/...;base64,...`` URL into a PIL image."""
    if data_url.startswith("data:"):
        data_url = data_url.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(data_url)))


def messages_to_internal(messages: list[Message]) -> list[dict[str, Any]]:
    """Translate OpenAI ``Message`` objects to the model's internal format.

    ``image_url`` parts whose URL is a ``data:`` URL are decoded to PIL images.
    Other URLs are passed through unchanged so the caller can fetch them.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        record: dict[str, Any] = {"role": msg.role}
        if isinstance(msg.content, str):
            record["content"] = msg.content
        else:
            parts: list[dict[str, Any]] = []
            for part in msg.content:
                if part.type == "text":
                    parts.append({"type": "text", "text": part.text or ""})
                elif part.type == "image_url" and part.image_url is not None:
                    url = part.image_url.url
                    if url.startswith("data:"):
                        parts.append({"type": "image", "image": base64_to_image(url)})
                    else:
                        parts.append(
                            {"type": "image_url", "image_url": {"url": url}}
                        )
            record["content"] = parts
        out.append(record)
    return out


def format_response_content(
    result: dict[str, Any]
) -> str | list[dict[str, Any]]:
    """Convert the model's ``generate`` output to OpenAI-style content."""
    if result["type"] == "text":
        return result["content"]
    if result["type"] == "image":
        url = image_to_base64(result["image"])
        return [
            {"type": "text", "text": result["content"]},
            {"type": "image_url", "image_url": {"url": url}},
        ]
    raise ValueError(f"Unknown result type: {result['type']!r}")


__all__ = [
    "image_to_base64",
    "base64_to_image",
    "messages_to_internal",
    "format_response_content",
]
