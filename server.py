"""
S1-Omni-Image API Server

OpenAI-compatible chat completions API with a built-in web UI.

Usage:
    python server.py --model /path/to/S1-Omni-Image-Preview --port 8000
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Any, Dict, List, Literal, Optional, Union

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from model import S1OmniImageModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# Request / Response schemas (OpenAI-compatible)
# ============================================================================

class ImageURL(BaseModel):
    url: str

class ContentPart(BaseModel):
    type: Literal["text", "image_url"]
    text: Optional[str] = None
    image_url: Optional[ImageURL] = None

class Message(BaseModel):
    model_config = {"populate_by_name": True}
    role: Literal["system", "user", "assistant"]
    content: Union[str, List[ContentPart]]
    name: Optional[str] = Field(default=None, exclude=True)

class ChatCompletionRequest(BaseModel):
    model: str = "s1-omni-image-preview"
    messages: List[Message]
    temperature: Optional[float] = Field(default=1.0, ge=0, le=2)
    top_p: Optional[float] = Field(default=0.9, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=2048, ge=1)
    stream: Optional[bool] = False
    height: Optional[int] = Field(default=1024, ge=256, le=2048)
    width: Optional[int] = Field(default=1024, ge=256, le=2048)
    num_inference_steps: Optional[int] = Field(default=50, ge=1, le=100)
    true_cfg_scale: Optional[float] = Field(default=4.0, ge=1, le=10)

class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Literal["stop", "length", "content_filter"] = "stop"

class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionResponseChoice]


class UTF8JSONResponse(JSONResponse):
    """JSONResponse that preserves Unicode characters (no \\uXXXX escaping)."""
    def render(self, content: Any) -> bytes:
        return json.dumps(content, ensure_ascii=False).encode("utf-8")


# ============================================================================
# Helpers
# ============================================================================

def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    image.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"

def base64_to_image(b64: str) -> Image.Image:
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(b64)))

def convert_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """Convert API messages to internal format."""
    internal = []
    for msg in messages:
        m = {"role": msg.role}
        if isinstance(msg.content, str):
            m["content"] = msg.content
        else:
            parts = []
            for part in msg.content:
                if part.type == "text":
                    parts.append({"type": "text", "text": part.text})
                elif part.type == "image_url":
                    url = part.image_url.url
                    if url.startswith("data:"):
                        parts.append({"type": "image", "image": base64_to_image(url)})
                    else:
                        parts.append({"type": "image_url", "image_url": {"url": url}})
            m["content"] = parts
        internal.append(m)
    return internal

def format_response(result: Dict[str, Any]) -> Union[str, List[Dict[str, Any]]]:
    """Convert model output to API response content."""
    if result["type"] == "text":
        return result["content"]
    elif result["type"] == "image":
        return [
            {"type": "text", "text": result["content"]},
            {"type": "image_url", "image_url": {"url": image_to_base64(result["image"])}}
        ]
    raise ValueError(f"Unknown result type: {result['type']}")


# ============================================================================
# Application
# ============================================================================

model_instance: Optional[S1OmniImageModel] = None
model_lock = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_instance, model_lock
    model_lock = asyncio.Lock()
    model_path = os.getenv("MODEL_PATH", "")
    if not model_path:
        raise RuntimeError("MODEL_PATH is required")
    logger.info(f"Loading model from {model_path}")
    model_instance = S1OmniImageModel.from_pretrained(
        model_path, device="cuda", torch_dtype=torch.bfloat16,
    )
    logger.info("Model ready.")
    yield
    if model_instance is not None:
        del model_instance
        torch.cuda.empty_cache()

app = FastAPI(
    title="S1-Omni-Image API",
    description="Unified multimodal understanding and generation",
    version="1.0.0",
    lifespan=lifespan,
    default_response_class=UTF8JSONResponse,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


# ============================================================================
# Routes
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return get_chat_html()

@app.get("/api")
async def api_info():
    return {"message": "S1-Omni-Image API", "version": "1.0.0", "docs": "/docs"}

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "s1-omni-image-preview",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "scienceone",
        }],
    }

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    if model_instance is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        processed = convert_messages(request.messages)
        loop = asyncio.get_event_loop()
        async with model_lock:
            result = await loop.run_in_executor(
                None,
                lambda: model_instance.generate(
                    messages=processed,
                    max_new_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    height=request.height,
                    width=request.width,
                    num_inference_steps=request.num_inference_steps,
                    true_cfg_scale=request.true_cfg_scale,
                ),
            )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            created=int(time.time()),
            model=request.model,
            choices=[ChatCompletionResponseChoice(
                index=0,
                message=Message(role="assistant", content=format_response(result)),
                finish_reason="stop",
            )],
        )
    except Exception as e:
        logger.error(f"Request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    if model_instance is None:
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    return {"status": "healthy"}


# ============================================================================
# Fallback UI
# ============================================================================

def get_chat_html() -> str:
    return '<html><body><h1>S1-Omni-Image</h1><p>index.html not found. Place it next to server.py.</p></body></html>'


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S1-Omni-Image Server")
    parser.add_argument("--model", type=str, required=True, help="Path to model directory")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpus", type=str, default=None, help="GPU IDs (e.g. '0,1')")
    args = parser.parse_args()

    os.environ["MODEL_PATH"] = args.model
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    logger.info(f"Starting server | model={args.model} | {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")
