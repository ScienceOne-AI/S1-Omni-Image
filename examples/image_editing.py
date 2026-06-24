"""Image editing with the S1-Omni-Image unified model.

Usage::

    python examples/image_editing.py \\
        --model /path/to/S1-Omni-Image \\
        --image input.png \\
        --instruction "make the sky a vivid sunset" \\
        --output edited.png
"""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from s1_omni_image import S1OmniImageModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output", default="edited.png")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model = S1OmniImageModel.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    src_image = Image.open(args.image).convert("RGB")

    result = model.generate(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": src_image},
                    {"type": "text", "text": args.instruction},
                ],
            }
        ],
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        seed=args.seed,
    )

    print("Assistant text:", result["content"])
    result["image"].save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
