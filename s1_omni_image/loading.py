"""Loading helpers for the unified S1-Omni-Image safetensors layout.

The unified format keeps every component (Qwen3-VL, alignment layer, DiT, VAE)
inside one set of sharded safetensors. Each tensor is namespaced by a prefix:

    qwen3_vl.<key>
    alignment_mlp.<key>
    dit.<key>
    vae.<key>

This module provides:

* :class:`UnifiedShardLoader` – an mmap-friendly view over the index/config.
* :func:`load_state_dict_from_shards` – assigns weights into a ``meta`` module.
* :func:`materialize_meta_module` – moves any leftover meta tensors to a
  device without zero-filling parameters that have already been assigned.
* :func:`fix_qwen3_rotary_inv_freq` / :func:`fix_qwen_image_rope_freqs` –
  rebuild RoPE buffers that are not part of the checkpoint.

The ``meta + assign`` path is critical for fast cold-start: tensors are
mmap'd from disk and bound directly to the module without an extra host copy.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

# --------------------------------------------------------------------------- #
# Sharded index & lazy state-dict view                                        #
# --------------------------------------------------------------------------- #

class _PrefixStateDict(Mapping):
    """Lazy ``Mapping`` exposing one prefix from a sharded safetensors index."""

    def __init__(
        self,
        model_dir: str,
        weight_map: dict[str, str],
        prefix: str,
        device: str = "cpu",
        torch_dtype: torch.dtype | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.prefix = prefix
        self.device = device
        self.torch_dtype = torch_dtype
        self._full_to_file = {
            key: filename
            for key, filename in weight_map.items()
            if key.startswith(prefix)
        }
        self._key_to_full = {
            key[len(prefix):]: key for key in self._full_to_file
        }
        self._file_handles: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self._key_to_full)

    def __iter__(self) -> Iterator[str]:
        return iter(self._key_to_full)

    def __contains__(self, key: object) -> bool:
        return key in self._key_to_full

    def __getitem__(self, key: str) -> torch.Tensor:
        full_key = self._key_to_full[key]
        handle = self._get_handle(self._full_to_file[full_key])
        tensor = handle.get_tensor(full_key)
        if self.torch_dtype is not None and tensor.dtype != self.torch_dtype:
            tensor = tensor.to(self.torch_dtype)
        return tensor

    def _get_handle(self, filename: str):
        if filename not in self._file_handles:
            path = os.path.join(self.model_dir, filename)
            self._file_handles[filename] = safe_open(
                path, framework="pt", device=str(self.device)
            )
        return self._file_handles[filename]

    def shard_groups(self) -> dict[str, list[tuple[str, str]]]:
        groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for local_key, full_key in self._key_to_full.items():
            groups[self._full_to_file[full_key]].append((local_key, full_key))
        return dict(groups)

    def close(self) -> None:
        self._file_handles.clear()


class UnifiedShardLoader:
    """Read the index/config of a unified S1-Omni-Image model directory."""

    INDEX_NAME = "model.safetensors.index.json"
    CONFIG_NAME = "config.json"

    def __init__(self, model_dir: str) -> None:
        self.model_dir = os.path.abspath(model_dir)
        config_path = os.path.join(self.model_dir, self.CONFIG_NAME)
        index_path = os.path.join(self.model_dir, self.INDEX_NAME)
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Missing unified config: {config_path}")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Missing safetensors index: {index_path}")
        with open(config_path, encoding="utf-8") as f:
            self.config = json.load(f)
        with open(index_path, encoding="utf-8") as f:
            self.index = json.load(f)
        self.weight_map: dict[str, str] = self.index["weight_map"]
        self.prefixes: dict[str, str] = self.config.get("prefixes", {})

    def prefix(self, name_or_prefix: str) -> str:
        if name_or_prefix.endswith("."):
            return name_or_prefix
        if name_or_prefix not in self.prefixes:
            raise KeyError(
                f"Unknown prefix name {name_or_prefix!r}; "
                f"available: {sorted(self.prefixes)}"
            )
        return self.prefixes[name_or_prefix]

    def keys_for(self, name_or_prefix: str) -> list[str]:
        prefix = self.prefix(name_or_prefix)
        return [k for k in self.weight_map if k.startswith(prefix)]


# --------------------------------------------------------------------------- #
# State-dict assignment from a shard reader                                   #
# --------------------------------------------------------------------------- #

ShardGetter = Callable[[str, str], torch.Tensor]


def load_state_dict_from_shards(
    module: nn.Module,
    prefix: str,
    keys: list[str],
    weight_map: dict[str, str],
    shard_getter: ShardGetter,
    strict: bool = True,
    device: str | None = None,
    dtype: torch.dtype | None = None,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[str], list[str]]:
    """Bind tensors from a sharded checkpoint into ``module`` using ``assign=True``.

    Parameters
    ----------
    module:
        Target module (typically ``meta``-initialised).
    prefix:
        Common prefix of the keys (e.g. ``"qwen3_vl."``); stripped before load.
    keys:
        Full keys (with prefix) to load from ``weight_map``.
    weight_map:
        ``key → shard_filename`` mapping.
    shard_getter:
        Callable ``(shard_filename, full_key) → Tensor``.
    progress:
        Optional callback invoked with each tensor's byte size after it is read,
        e.g. ``tqdm.update``; used to drive a global loading progress bar.
    """
    prefix_len = len(prefix)
    state: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in keys:
        tensor = shard_getter(weight_map[key], key)
        if device is not None:
            tensor = tensor.to(
                device=device,
                dtype=dtype if dtype is not None else tensor.dtype,
            )
        state[key[prefix_len:]] = tensor
        if progress is not None:
            progress(tensor.element_size() * tensor.nelement())

    result = module.load_state_dict(state, strict=strict, assign=True)
    return list(result.missing_keys), list(result.unexpected_keys)


# --------------------------------------------------------------------------- #
# Meta-module finalisation                                                    #
# --------------------------------------------------------------------------- #

def materialize_meta_module(
    module: nn.Module, device: str, dtype: torch.dtype
) -> nn.Module:
    """Move assigned tensors onto ``device``, materialise leftover meta buffers.

    .. warning::
        Do **not** call ``module.to_empty(...)`` on the whole module – that
        would zero-fill weights already assigned, and Qwen3 will then emit
        garbled output. Only leaf modules that still hold ``meta`` tensors
        are materialised here.
    """
    for param in module.parameters():
        if not param.is_meta:
            param.data = param.data.to(
                device=device,
                dtype=dtype if param.is_floating_point() else param.dtype,
            )
    for buf in module.buffers():
        if not buf.is_meta:
            buf.data = buf.data.to(
                device=device,
                dtype=dtype if buf.is_floating_point() else buf.dtype,
            )

    for mod in module.modules():
        has_meta = any(t.is_meta for t in mod.parameters()) or any(
            t.is_meta for t in mod.buffers()
        )
        child_has_meta = any(
            any(t.is_meta for t in child.parameters())
            or any(t.is_meta for t in child.buffers())
            for child in mod.children()
        )
        if has_meta and not child_has_meta and hasattr(mod, "to_empty"):
            mod.to_empty(device=device)

    return module


# --------------------------------------------------------------------------- #
# RoPE buffer fix-ups                                                         #
# --------------------------------------------------------------------------- #

def fix_qwen3_rotary_inv_freq(model: nn.Module, device: str) -> None:
    """Rebuild RoPE ``inv_freq`` buffers for Qwen3-VL after ``meta + assign``.

    ``module.to_empty`` would leave these buffers zero-initialised, which
    causes the language model to emit repeated/garbled tokens.
    """
    inner = getattr(model, "model", model)
    text_rope = inner.language_model.rotary_emb
    inv_freq, attention_scaling = text_rope.rope_init_fn(text_rope.config, device)
    text_rope.register_buffer("inv_freq", inv_freq.to(device=device), persistent=False)
    text_rope.original_inv_freq = text_rope.inv_freq
    text_rope.attention_scaling = attention_scaling

    vis_cfg = inner.visual.config
    head_dim = vis_cfg.hidden_size // vis_cfg.num_heads
    dim = head_dim // 2
    theta = 10000.0
    inv_freq_vis = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
    )
    inner.visual.rotary_pos_emb.register_buffer(
        "inv_freq", inv_freq_vis.to(device=device), persistent=False
    )


def fix_qwen_image_rope_freqs(transformer: nn.Module, device: str = "cpu") -> None:
    """Rebuild ``pos_freqs`` / ``neg_freqs`` on ``transformer.pos_embed``.

    These tensors are not registered as buffers and are therefore not part of
    the state-dict, so they remain on ``meta`` after a ``meta + assign`` load.
    Following :class:`diffusers.QwenEmbedRope` we keep them on CPU; the model
    moves them to the correct device on each forward pass.
    """
    pe = getattr(transformer, "pos_embed", None)
    if pe is None:
        return
    freqs = getattr(pe, "pos_freqs", None)
    if freqs is None or not getattr(freqs, "is_meta", False):
        return

    pos_index = torch.arange(4096)
    neg_index = torch.arange(4096).flip(0) * -1 - 1
    pe.pos_freqs = torch.cat(
        [
            pe.rope_params(pos_index, pe.axes_dim[0], pe.theta),
            pe.rope_params(pos_index, pe.axes_dim[1], pe.theta),
            pe.rope_params(pos_index, pe.axes_dim[2], pe.theta),
        ],
        dim=1,
    )
    pe.neg_freqs = torch.cat(
        [
            pe.rope_params(neg_index, pe.axes_dim[0], pe.theta),
            pe.rope_params(neg_index, pe.axes_dim[1], pe.theta),
            pe.rope_params(neg_index, pe.axes_dim[2], pe.theta),
        ],
        dim=1,
    )


def forward_qwen3(
    model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Return the last hidden states of the Qwen3-VL backbone (text-only path)."""
    if hasattr(model, "language_model"):
        try:
            out = model.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            return out.hidden_states[-1]
        except Exception:
            pass

    inner = getattr(model, "model", None)
    if inner is not None and callable(inner):
        try:
            out = inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            return out.hidden_states[-1]
        except Exception:
            pass

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    return out.hidden_states[-1]


__all__ = [
    "UnifiedShardLoader",
    "load_state_dict_from_shards",
    "materialize_meta_module",
    "fix_qwen3_rotary_inv_freq",
    "fix_qwen_image_rope_freqs",
    "forward_qwen3",
]
