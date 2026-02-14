"""Utility functions for S1-Omni-Image inference."""

import re
import torch
import numpy as np
from typing import List, Dict, Any, Union, Optional, Tuple
from PIL import Image
from transformers import StoppingCriteria


class StopOnTokens(StoppingCriteria):
    """Stop generation when a specified token is produced."""

    def __init__(self, stop_token_ids: List[int]):
        self.stop_token_ids = stop_token_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for stop_id in self.stop_token_ids:
            if input_ids[0, -1] == stop_id:
                return True
        return False


def pack_latents(latents, batch_size, num_channels_latents, height, width):
    """Pack latents into 2x2 patches for the transformer."""
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)
    return latents


def unpack_latents(latents, height, width, vae_scale_factor):
    """Unpack latents from patches back to spatial layout."""
    batch_size, num_patches, channels = latents.shape

    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

    return latents


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096,
                    base_shift=0.5, max_shift=1.15):
    """Calculate timestep shift based on sequence length."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


def load_image(image_input: Union[str, Image.Image]) -> Image.Image:
    """Load and convert an image to RGB."""
    if isinstance(image_input, str):
        return Image.open(image_input).convert('RGB')
    elif isinstance(image_input, Image.Image):
        return image_input.convert('RGB')
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")


# ============================================================
# Text parsing and model forward helpers
# ============================================================

def find_target_content(text: str) -> Optional[Tuple[str, int, int, str]]:
    """
    Extract content from <image_gen>, <image_edit>, or post-think regions.

    Returns:
        (content, char_start, char_end, tag_type) or None
    """
    for nl in ['\n', '\\n']:
        sep = re.escape(nl)
        m = re.search(rf'<image_gen>{sep}(.*?){sep}</image_gen>', text, re.DOTALL)
        if m:
            return m.group(1), m.start(1), m.end(1), 'image_gen'

        m = re.search(rf'<image_edit>{sep}(.*?){sep}</image_edit>', text, re.DOTALL)
        if m:
            return m.group(1), m.start(1), m.end(1), 'image_edit'

        m = re.search(
            re.escape(f'</think>{nl}{nl}{nl}') + r'(.*?)' + re.escape('<|im_end|>'),
            text, re.DOTALL
        )
        if m:
            return m.group(1), m.start(1), m.end(1), 'text_only'

    return None


def find_token_span(tokenizer, text: str, char_start: int, char_end: int) -> Tuple[int, int]:
    """Map character offsets to token offsets."""
    try:
        enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=4096)
        tok_s = tok_e = None
        for idx, (cs, ce) in enumerate(enc['offset_mapping']):
            if cs == ce:
                continue
            if tok_s is None and ce > char_start:
                tok_s = idx
            if cs < char_end:
                tok_e = idx + 1
        if tok_s is not None and tok_e is not None:
            return tok_s, tok_e
    except Exception:
        pass
    # Fallback: segment-based tokenization
    n_pre = len(tokenizer(text[:char_start], truncation=True, max_length=4096)['input_ids'])
    n_tot = len(tokenizer(text[:char_end], truncation=True, max_length=4096)['input_ids'])
    return n_pre, n_tot


def forward_qwen3(model, input_ids, attention_mask):
    """Get last-layer hidden states from Qwen3-VL with full attention mask."""
    if hasattr(model, 'language_model'):
        try:
            out = model.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            return out.hidden_states[-1]
        except Exception:
            pass

    if hasattr(model, 'model') and callable(getattr(model, 'model', None)):
        try:
            out = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            return out.hidden_states[-1]
        except Exception:
            pass

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True
    )
    return out.hidden_states[-1]


# ============================================================
# DiT conditioning templates
# ============================================================

EDIT_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, texture, "
    "objects, background), then explain how the user's text instruction should "
    "alter or modify the image. Generate a new image that meets the user's "
    "requirements while maintaining consistency with the original input where "
    "appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
EDIT_DROP_IDX = 64

T2I_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
T2I_DROP_IDX = 34