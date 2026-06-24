"""Call a running ``s1-omni-image-serve`` instance over the OpenAI-compatible API.

Usage::

    python examples/chat_completions.py \\
        --base-url http://localhost:55322 \\
        --prompt "an oil painting of a fox in a top hat" \\
        --output fox.png
"""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from urllib import request as urlrequest

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    payload = {
        "model": "s1-omni-image",
        "messages": [{"role": "user", "content": args.prompt}],
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.steps,
    }
    req = urlrequest.Request(
        f"{args.base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlrequest.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    content = body["choices"][0]["message"]["content"]
    if isinstance(content, str):
        print("Text response:", content)
        return

    text_parts = [part["text"] for part in content if part.get("type") == "text"]
    image_parts = [part["image_url"]["url"] for part in content if part.get("type") == "image_url"]

    print("Assistant text:", " ".join(text_parts))

    if image_parts:
        url = image_parts[0]
        if url.startswith("data:"):
            url = url.split(",", 1)[1]
        Image.open(BytesIO(base64.b64decode(url))).save(args.output)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
