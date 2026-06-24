"""Command-line entry point: ``python -m s1_omni_image.server`` or ``s1-omni-image-serve``."""

from __future__ import annotations

import argparse
import logging
import os
import sys

import torch
import uvicorn

from .._version import __version__


def _parse_dtype(name: str) -> torch.dtype:
    table = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in table:
        raise argparse.ArgumentTypeError(
            f"Unsupported dtype {name!r}; choose from {sorted(table)}"
        )
    return table[name]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="s1-omni-image-serve",
        description=(
            "Start the S1-Omni-Image API server (OpenAI-compatible). "
            "The --model argument is the path to a unified S1-Omni-Image model "
            "directory (config.json + sharded safetensors + tokenizer)."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the unified model directory.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--gpus",
        default=None,
        help='Comma-separated GPU ids to expose, e.g. "0,1". Sets CUDA_VISIBLE_DEVICES.',
    )
    parser.add_argument(
        "--dtype",
        type=_parse_dtype,
        default=torch.bfloat16,
        help="Floating-point dtype: bfloat16 (default), float16, or float32.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Default device for components without an explicit assignment (default: cuda).",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Uvicorn log level (default: info).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    log = logging.getLogger("s1_omni_image.server")
    log.info("S1-Omni-Image %s", __version__)
    log.info("  model:   %s", args.model)
    log.info("  device:  %s (dtype=%s)", args.device, args.dtype)
    log.info("  bind:    %s:%d", args.host, args.port)
    log.info("  CUDA_VISIBLE_DEVICES=%s", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))

    # Late import so ``--help`` / ``--version`` do not load heavy deps.
    from .app import create_app

    app = create_app(
        model_path=args.model,
        torch_dtype=args.dtype,
        device=args.device,
    )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        workers=1,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
