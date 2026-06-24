"""FastAPI application factory.

The app exposes an OpenAI-compatible chat completions endpoint plus a small
in-browser playground at ``/``. Build it with :func:`create_app` and run with
``uvicorn``; the ``__main__`` module wires both up for the ``s1-omni-image-serve``
command-line entry point.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .._version import __version__
from ..modeling import S1OmniImageModel
from .conversion import format_response_content, image_to_base64, messages_to_internal
from .schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    Message,
    ModelInfo,
    ModelList,
    Usage,
)

logger = logging.getLogger("s1_omni_image.server")

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_HTML = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")


class _ServerState:
    """Container for global server state, populated in lifespan."""

    model: S1OmniImageModel | None = None
    lock: asyncio.Lock | None = None


def create_app(
    model_path: str,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    cors_origins: list | None = None,
) -> FastAPI:
    """Create the FastAPI app.

    The model is loaded inside the ``lifespan`` so that ``--reload`` and
    autoscaling-friendly deployments work as expected. ``model_path`` is
    captured at app-creation time and frozen.
    """
    state = _ServerState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.lock = asyncio.Lock()
        logger.info("Loading unified model from %s ...", model_path)
        state.model = S1OmniImageModel.from_pretrained(
            model_path, device=device, torch_dtype=torch_dtype
        )
        logger.info("Model loaded.")
        try:
            yield
        finally:
            state.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Server shut down")

    app = FastAPI(
        title="S1-Omni-Image API",
        description="OpenAI-compatible API for the S1-Omni-Image unified multimodal model.",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ----------------------------- Routes ----------------------------- #

    @app.get("/", response_class=HTMLResponse)
    async def root() -> str:
        """Serve the in-browser chat playground."""
        return _INDEX_HTML

    @app.get("/api")
    async def api_info():
        return {
            "name": "S1-Omni-Image API",
            "version": __version__,
            "docs": "/docs",
        }

    @app.get("/health")
    async def health_check():
        if state.model is None:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "message": "Model not loaded"},
            )
        return {"status": "healthy"}

    @app.get("/v1/models", response_model=ModelList)
    async def list_models() -> ModelList:
        return ModelList(
            data=[ModelInfo(id="s1-omni-image", created=int(time.time()))]
        )

    def _stream_event_payload(event: dict[str, Any]) -> dict[str, Any]:
        """Map a model stream event to the JSON payload sent over SSE."""
        etype = event["type"]
        if etype == "delta":
            return {"type": "delta", "text": event["text"]}
        if etype == "image_start":
            return {"type": "image_start", "task": event.get("task")}
        if etype == "image":
            return {
                "type": "image",
                "task": event.get("task"),
                "content": event.get("content", ""),
                "image_url": image_to_base64(event["image"]),
            }
        if etype == "text":
            return {
                "type": "text",
                "task": event.get("task", "chat"),
                "content": event.get("content", ""),
            }
        return {"type": etype}

    async def _sse_stream(request: ChatCompletionRequest):
        """Bridge the blocking ``generate_stream`` generator to async SSE frames.

        The model runs in a worker thread (it holds the GPU); events are pushed
        onto an asyncio queue and serialised as ``text/event-stream`` frames.
        The model lock is held for the whole stream so requests stay serialised.
        """
        internal_messages = messages_to_internal(request.messages)
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()

        def _worker() -> None:
            try:
                for event in state.model.generate_stream(
                    messages=internal_messages,
                    mode=request.mode or "auto",
                    max_new_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    height=request.height,
                    width=request.width,
                    num_inference_steps=request.num_inference_steps,
                    true_cfg_scale=request.true_cfg_scale,
                    seed=request.seed,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:  # noqa: BLE001 - relay error to client
                logger.exception("Streaming inference failed: %s", exc)
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "error", "message": str(exc)}
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        async with state.lock:
            worker = loop.run_in_executor(None, _worker)
            while True:
                event = await queue.get()
                if event is sentinel:
                    break
                payload = _stream_event_payload(event)
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            await worker
        yield "data: [DONE]\n\n"

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(request: ChatCompletionRequest):
        if state.model is None or state.lock is None:
            raise HTTPException(status_code=503, detail="Service not initialised")

        if request.stream:
            return StreamingResponse(
                _sse_stream(request),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            internal_messages = messages_to_internal(request.messages)
            loop = asyncio.get_event_loop()

            async with state.lock:
                result = await loop.run_in_executor(
                    None,
                    lambda: state.model.generate(
                        messages=internal_messages,
                        mode=request.mode or "auto",
                        max_new_tokens=request.max_tokens,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        height=request.height,
                        width=request.width,
                        num_inference_steps=request.num_inference_steps,
                        true_cfg_scale=request.true_cfg_scale,
                        seed=request.seed,
                    ),
                )

            content = format_response_content(result)
            return ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
                created=int(time.time()),
                model=request.model,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=Message(role="assistant", content=content),
                        finish_reason="stop",
                    )
                ],
                usage=Usage(),
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - relay error to client
            logger.exception("Inference failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


__all__ = ["create_app"]
