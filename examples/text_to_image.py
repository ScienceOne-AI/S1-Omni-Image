"""Text-to-image with the S1-Omni-Image unified model (no server, in-process).

Usage::

    python examples/text_to_image.py \\
        --model /path/to/S1-Omni-Image \\
        --prompt "a snow leopard sitting on a moss-covered rock at dawn" \\
        --output cat.png
"""

from __future__ import annotations

import argparse

import torch

from s1_omni_image import S1OmniImageModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to the unified model directory.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model = S1OmniImageModel.from_pretrained(args.model, torch_dtype=torch.bfloat16)

    result = model.generate(
        messages=[{"role": "user", "content": args.prompt}],
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        true_cfg_scale=args.cfg,
        seed=args.seed,
    )

    print("Assistant text:", result["content"])
    result["image"].save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
