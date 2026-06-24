"""Internal helpers shared across S1-Omni-Image modules.

Three concerns live here:

* **Latent packing/unpacking** – the patchify/unpatchify pair used by the
  Qwen-Image diffusion pipeline (8×8 → 16×16 patches).
* **Image normalisation** – preparing PIL images for the multimodal encoder.
* **Tokenizer helpers** – computing the prefix length of a chat template
  (``drop_idx``) so the assistant turn can be sliced out cleanly.

These helpers are intentionally framework-light and free of side effects on
import.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

# --------------------------------------------------------------------------- #
# Latent packing                                                              #
# --------------------------------------------------------------------------- #

def pack_latents(
    latents: torch.Tensor,
    batch_size: int,
    num_channels_latents: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Patchify ``[B, C, H, W]`` latents into ``[B, (H/2)*(W/2), C*4]``.

    Mirrors :class:`diffusers.pipelines.QwenImagePipeline`.
    """
    latents = latents.view(
        batch_size, num_channels_latents, height // 2, 2, width // 2, 2
    )
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(
        batch_size, (height // 2) * (width // 2), num_channels_latents * 4
    )
    return latents


def unpack_latents(
    latents: torch.Tensor, height: int, width: int, vae_scale_factor: int
) -> torch.Tensor:
    """Inverse of :func:`pack_latents`."""
    batch_size, _num_patches, channels = latents.shape

    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)
    return latents


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    """Linear shift schedule, as in :class:`QwenImagePipeline`."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


# --------------------------------------------------------------------------- #
# Images                                                                      #
# --------------------------------------------------------------------------- #

def resize_for_encoder(image: Image.Image, target_area: int = 1024 * 1024) -> Image.Image:
    """Resize a PIL image so that its area is ~``target_area``, dimensions multiples of 32."""
    ratio = image.size[0] / image.size[1]
    w = math.sqrt(target_area * ratio)
    h = w / ratio
    w = max(round(w / 32) * 32, 32)
    h = max(round(h / 32) * 32, 32)
    return image.resize((int(w), int(h)))


def load_image(image_input: str | Image.Image) -> Image.Image:
    """Load a PIL RGB image from a path or pass-through an existing image."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, str):
        return Image.open(image_input).convert("RGB")
    raise ValueError(f"Unsupported image input type: {type(image_input)}")


# --------------------------------------------------------------------------- #
# Tokenizer helpers                                                           #
# --------------------------------------------------------------------------- #

def compute_drop_idx(tokenizer, template: str) -> int:
    """Return the number of tokens occupied by the prompt prefix in ``template``.

    The prefix is everything before the ``{}`` placeholder (system + the user
    turn header). The DiT condition is the slice ``[drop_idx:valid_len]`` of
    the aligned hidden states, so this index must match training exactly.
    """
    prefix = template.split("{}", 1)[0]
    encoded = tokenizer(prefix, return_tensors="pt")
    return encoded["input_ids"].shape[1]


__all__ = [
    "pack_latents",
    "unpack_latents",
    "calculate_shift",
    "resize_for_encoder",
    "load_image",
    "compute_drop_idx",
]
