"""Runtime compatibility shims for third-party dependencies.

Call :func:`apply_compat_patches` once, early in process startup, to smooth over
version differences between PyTorch and diffusers/transformers. Every patch is
idempotent and only takes effect when the installed version actually needs it.
"""

from __future__ import annotations

import inspect

import torch

__all__ = ["apply_compat_patches"]


def _patch_sdpa_enable_gqa() -> None:
    """Tolerate the ``enable_gqa`` kwarg on ``scaled_dot_product_attention``.

    ``diffusers >= 0.38`` always forwards ``enable_gqa`` to PyTorch's SDPA, but
    that argument only exists on ``torch >= 2.5``. On older torch we drop it
    (Qwen-Image's DiT uses full multi-head attention, so it is always ``False``)
    and, as a safety net, emulate grouped-query attention by repeating the KV
    heads when the flag is set.
    """
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    try:
        if "enable_gqa" in inspect.signature(orig_sdpa).parameters:
            return
    except (ValueError, TypeError):
        pass

    def sdpa_compat(query, key, value, *args, enable_gqa=False, **kwargs):
        if enable_gqa:
            n_q, n_kv = query.shape[-3], key.shape[-3]
            if n_kv and n_q % n_kv == 0 and n_q != n_kv:
                rep = n_q // n_kv
                key = key.repeat_interleave(rep, dim=-3)
                value = value.repeat_interleave(rep, dim=-3)
        return orig_sdpa(query, key, value, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = sdpa_compat


def apply_compat_patches() -> None:
    """Apply every runtime compatibility patch. Safe to call more than once."""
    _patch_sdpa_enable_gqa()
