"""OpenAI-compatible request/response schemas (Pydantic v2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Request                                                                     #
# --------------------------------------------------------------------------- #

class ImageURL(BaseModel):
    url: str


class ContentPart(BaseModel):
    type: Literal["text", "image_url"]
    text: str | None = None
    image_url: ImageURL | None = None


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[ContentPart]
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI ChatCompletion request, extended with S1-Omni-Image image controls."""

    model: str = "s1-omni-image"
    messages: list[Message]
    temperature: float | None = Field(default=0.7, ge=0, le=2)
    top_p: float | None = Field(default=0.9, ge=0, le=1)
    max_tokens: int | None = Field(default=2048, ge=1)
    stream: bool | None = False

    # Routing: "auto" lets the model decide (text reply vs. image), the others
    # force a specific task.
    mode: Literal["auto", "t2i", "edit", "chat"] | None = "auto"

    # S1-Omni-Image specific
    height: int | None = Field(default=1024, ge=256, le=2048)
    width: int | None = Field(default=1024, ge=256, le=2048)
    num_inference_steps: int | None = Field(default=50, ge=1, le=100)
    true_cfg_scale: float | None = Field(default=4.0, ge=1, le=10)
    seed: int | None = Field(default=42)


# --------------------------------------------------------------------------- #
# Response                                                                    #
# --------------------------------------------------------------------------- #

class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Literal["stop", "length", "content_filter"] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionResponseChoice]
    usage: Usage = Field(default_factory=Usage)


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "s1-omni-image"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


__all__ = [
    "ImageURL",
    "ContentPart",
    "Message",
    "ChatCompletionRequest",
    "Usage",
    "ChatCompletionResponseChoice",
    "ChatCompletionResponse",
    "ModelInfo",
    "ModelList",
]
