# S1-Omni-Image API Guide

S1-Omni-Image provides an **OpenAI-compatible** REST API. You can use any OpenAI client library or HTTP client to interact with the model.

## Base URL

```
http://<host>:<port>
```

Default: `http://localhost:8000`

---

## Endpoints

### `POST /v1/chat/completions`

Main inference endpoint. Supports text chat, visual QA, text-to-image, and image editing.

#### Request Body

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | string | `"s1-omni-image-preview"` | Model identifier |
| `messages` | array | *required* | Array of message objects |
| `temperature` | float | `0.7` | Sampling temperature (0-2) |
| `top_p` | float | `0.9` | Nucleus sampling parameter |
| `max_tokens` | int | `2048` | Maximum tokens to generate |
| `stream` | bool | `false` | Streaming (not yet supported) |
| `height` | int | `1024` | Output image height (256-2048) |
| `width` | int | `1024` | Output image width (256-2048) |
| `num_inference_steps` | int | `50` | Diffusion denoising steps |
| `true_cfg_scale` | float | `4.0` | Classifier-free guidance scale |

#### Message Format

```json
{
  "role": "user",
  "content": "Generate a beautiful sunset over the ocean."
}
```

For multimodal input (image + text):

```json
{
  "role": "user",
  "content": [
    {
      "type": "image_url",
      "image_url": { "url": "data:image/png;base64,..." }
    },
    {
      "type": "text",
      "text": "What is in this image?"
    }
  ]
}
```

#### Response

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1707000000,
  "model": "s1-omni-image-preview",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "..." 
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0
  }
}
```

**Response content types:**

- **Text-only**: `content` is a plain string.
- **With image**: `content` is an array:
  ```json
  [
    {
      "type": "text",
      "text": "<think>...</think>\n<image_gen>...</image_gen>"
    },
    {
      "type": "image_url",
      "image_url": {
        "url": "data:image/png;base64,..."
      }
    }
  ]
  ```

---

## Examples

### 1. Text Chat

```python
import requests

resp = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "s1-omni-image-preview",
    "messages": [{"role": "user", "content": "Hello, who are you?"}],
})
print(resp.json()["choices"][0]["message"]["content"])
```

### 2. Text-to-Image

```python
resp = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "s1-omni-image-preview",
    "messages": [
        {"role": "user", "content": "Generate an image of a white cat wearing a tiny hat."}
    ],
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 50,
})

result = resp.json()["choices"][0]["message"]
if isinstance(result["content"], list):
    for part in result["content"]:
        if part["type"] == "image_url":
            # part["image_url"]["url"] is a base64 data URI
            print("Image generated!")
```

### 3. Image Editing

```python
import base64

with open("input.jpg", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "s1-omni-image-preview",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": "Change the sky to a purple sunset."}
        ]
    }],
})
```

### 4. Visual Question Answering

```python
resp = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "s1-omni-image-preview",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": "Describe this image in detail."}
        ]
    }],
})
print(resp.json()["choices"][0]["message"]["content"])
```



### 5. Using cURL

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "s1-omni-image-preview",
    "messages": [{"role": "user", "content": "Generate an image of a dragon."}],
    "height": 1024,
    "width": 1024
  }'
```

---

## Other Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI chat interface |
| `GET` | `/v1/models` | List available models |
| `GET` | `/health` | Health check |
| `GET` | `/api` | API info |
| `GET` | `/docs` | Swagger UI (auto-generated) |
