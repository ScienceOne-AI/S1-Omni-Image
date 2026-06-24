"""
S1-Omni-Image unified model.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from math import prod
from typing import Any

import torch
import torch.nn as nn
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImageTransformer2DModel,
)
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from safetensors import safe_open
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoTokenizer,
    GenerationConfig,
    Qwen3VLForConditionalGeneration,
    TextIteratorStreamer,
)

from ._compat import apply_compat_patches
from .alignment import AlignmentLayer
from .loading import (
    fix_qwen3_rotary_inv_freq,
    fix_qwen_image_rope_freqs,
    forward_qwen3,
    load_state_dict_from_shards,
    materialize_meta_module,
)
from .prompts import (
    DEFAULT_SYSTEM_PROMPT,
    QWEN3_EDIT_TEMPLATE,
    QWEN3_T2I_TEMPLATE,
)
from .utils import (
    calculate_shift,
    compute_drop_idx,
    load_image,
    pack_latents,
    resize_for_encoder,
    unpack_latents,
)

# diffusers forwards an ``enable_gqa`` kwarg to SDPA that only exists on
# torch >= 2.5; patch it before any transformer forward runs.
apply_compat_patches()


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

@dataclass
class GenerationDefaults:
    """Default sampling parameters for ``S1OmniImageModel.generate``."""

    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    height: int = 1024
    width: int = 1024
    num_inference_steps: int = 50
    guidance_scale: float = 1.0
    true_cfg_scale: float = 4.0
    seed: int = 42


@dataclass
class DeviceMap:
    """Per-component device assignment.

    A small helper rather than a free-form ``dict`` so user-facing errors
    surface immediately (typos in component names, missing keys, etc).
    """

    qwen3_vl: str = "cuda"
    alignment_layer: str = "cuda"
    transformer: str = "cuda"
    vae: str = "cuda"

    @classmethod
    def auto(cls, default_device: str = "cuda") -> DeviceMap:
        """Heuristic placement: Qwen3-VL on cuda:0, the rest on cuda:1 if available."""
        if default_device.startswith("cuda") and torch.cuda.device_count() >= 2:
            return cls(
                qwen3_vl="cuda:0",
                alignment_layer="cuda:1",
                transformer="cuda:1",
                vae="cuda:1",
            )
        return cls(
            qwen3_vl=default_device,
            alignment_layer=default_device,
            transformer=default_device,
            vae=default_device,
        )

    @classmethod
    def from_dict(cls, mapping: dict[str, str] | None, default_device: str) -> DeviceMap:
        if mapping is None:
            return cls.auto(default_device)
        return cls(
            qwen3_vl=mapping.get("qwen3_vl", default_device),
            alignment_layer=mapping.get(
                "alignment_layer", mapping.get("alignment_mlp", default_device)
            ),
            transformer=mapping.get("transformer", mapping.get("dit", default_device)),
            vae=mapping.get("vae", default_device),
        )


# --------------------------------------------------------------------------- #
# zero_cond_t modulation helpers (image editing)                              #
# --------------------------------------------------------------------------- #

def _modulate_with_index(
    x: torch.Tensor, mod_params: torch.Tensor, index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token modulation that selects between two timestep conditionings.

    ``mod_params`` is shaped ``[2, 3*dim]`` – row 0 is computed from the real
    timestep, row 1 from the zero timestep. ``index`` (``[1, L]``) chooses
    which row applies to each token (output tokens use 0, conditioning image
    tokens use 1). Used by :func:`S1OmniImageModel._dit_forward_zero_cond_t`.
    """
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    shift_0, shift_1 = shift[0:1], shift[1:2]
    scale_0, scale_1 = scale[0:1], scale[1:2]
    gate_0, gate_1 = gate[0:1], gate[1:2]

    idx = index.unsqueeze(-1)
    s = torch.where(idx == 0, shift_0.unsqueeze(1), shift_1.unsqueeze(1))
    sc = torch.where(idx == 0, scale_0.unsqueeze(1), scale_1.unsqueeze(1))
    g = torch.where(idx == 0, gate_0.unsqueeze(1), gate_1.unsqueeze(1))
    return x * (1 + sc) + s, g


def _modulate_simple(
    x: torch.Tensor, mod_params: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard adaLN modulation, ``mod_params`` shaped ``[B, 3*dim]``."""
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)


# --------------------------------------------------------------------------- #
# Main class                                                                  #
# --------------------------------------------------------------------------- #

class S1OmniImageModel:
    """Unified S1-Omni-Image inference model.

    The recommended entry point is :meth:`from_pretrained`. The constructor
    is exposed for advanced users that want to assemble the model from
    components they have already loaded.
    """

    def __init__(
        self,
        qwen3_model: Qwen3VLForConditionalGeneration,
        qwen3_tokenizer,
        qwen3_processor,
        alignment_layer: AlignmentLayer,
        transformer: QwenImageTransformer2DModel,
        vae: AutoencoderKLQwenImage,
        scheduler: FlowMatchEulerDiscreteScheduler,
        config: dict,
        device: str = "cuda",
    ) -> None:
        self.qwen3_model = qwen3_model
        self.qwen3_tokenizer = qwen3_tokenizer
        self.qwen3_processor = qwen3_processor
        self.alignment_layer = alignment_layer
        self.transformer = transformer
        self.vae = vae
        self.scheduler = scheduler
        self.config = config
        self.device = device

        self.vae_scale_factor = 8
        self.image_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor * 2
        )

        defaults = GenerationDefaults()
        gen_cfg = config.get("generation", {})
        img_cfg = config.get("image_generation", {})
        self.defaults = GenerationDefaults(
            max_new_tokens=gen_cfg.get("max_new_tokens", defaults.max_new_tokens),
            temperature=gen_cfg.get("temperature", defaults.temperature),
            top_p=gen_cfg.get("top_p", defaults.top_p),
            do_sample=gen_cfg.get("do_sample", defaults.do_sample),
            height=img_cfg.get("default_height", defaults.height),
            width=img_cfg.get("default_width", defaults.width),
            num_inference_steps=img_cfg.get(
                "num_inference_steps", defaults.num_inference_steps
            ),
            guidance_scale=img_cfg.get("guidance_scale", defaults.guidance_scale),
            true_cfg_scale=img_cfg.get("true_cfg_scale", defaults.true_cfg_scale),
            seed=img_cfg.get("seed", defaults.seed),
        )

        self.system_prompt = config.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        self.gen_drop_idx: int | None = None
        self.edit_drop_idx: int | None = None

        # Special tokens the LM emits to request image synthesis. Resolved in
        # ``from_pretrained``; used by ``generate`` to route between a text-only
        # reply and the diffusion pipeline.
        self.image_gen_token_id: int | None = None
        self.image_edit_token_id: int | None = None

    # ------------------------------------------------------------------ #
    # Loading                                                            #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: dict[str, str] | None = None,
        attn_implementation: str = "flash_attention_2",
        verbose: bool = True,
    ) -> S1OmniImageModel:
        """Load an S1-Omni-Image unified model from a single directory.

        Parameters
        ----------
        model_path:
            Path to a unified S1-Omni-Image model directory (``config.json`` +
            ``model.safetensors.index.json`` + sharded ``safetensors`` +
            tokenizer files).
        device:
            Default device for components without an explicit assignment.
        torch_dtype:
            Floating-point dtype to cast parameters into; defaults to
            ``bfloat16``. Use ``torch.float16`` for older GPUs.
        device_map:
            Optional explicit per-component placement. See :class:`DeviceMap`.
        attn_implementation:
            Passed to :class:`transformers.Qwen3VLForConditionalGeneration`.
            Falls back to the default attention if Flash-Attention 2 is
            unavailable.
        verbose:
            If True, prints loading progress.
        """
        # A live progress bar only makes sense on an interactive terminal;
        # when stdout/stderr is redirected (file, systemd, nohup) fall back to
        # plain per-component log lines so logs stay readable.
        use_progress_bar = verbose and sys.stderr.isatty()
        if use_progress_bar:
            def log(*args: Any) -> None:
                tqdm.write(" ".join(str(a) for a in args))
        elif verbose:
            log = print
        else:
            def log(*_args: Any, **_kwargs: Any) -> None:
                return None
        t_total = time.time()

        device_map_obj = DeviceMap.from_dict(device_map, device)

        log("=" * 70)
        log(f"[S1-Omni-Image] loading {model_path}")
        log("=" * 70)
        for comp, dev in vars(device_map_obj).items():
            log(f"  {comp:>16} -> {dev}")

        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        prefixes: dict[str, str] = config["prefixes"]

        with open(
            os.path.join(model_path, "model.safetensors.index.json"), encoding="utf-8"
        ) as f:
            index = json.load(f)
        weight_map: dict[str, str] = index["weight_map"]
        log(
            f"  index: {len(weight_map)} tensors across "
            f"{len(set(weight_map.values()))} shards"
        )

        total_bytes = index.get("metadata", {}).get("total_size")
        progress_bar = tqdm(
            total=total_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Loading weights",
            disable=not use_progress_bar,
        )

        prefix_to_keys: dict[str, list[str]] = {name: [] for name in prefixes}
        for key in weight_map:
            for name, prefix in prefixes.items():
                if key.startswith(prefix):
                    prefix_to_keys[name].append(key)
                    break

        # Lazy mmap'd shard handles, shared across components.
        shard_handles: dict[str, Any] = {}

        def get_shard(filename: str):
            if filename not in shard_handles:
                shard_handles[filename] = safe_open(
                    os.path.join(model_path, filename), framework="pt", device="cpu"
                )
            return shard_handles[filename]

        def shard_tensor(filename: str, key: str) -> torch.Tensor:
            return get_shard(filename).get_tensor(key)

        def load_component(
            module: nn.Module,
            prefix_name: str,
            target_device: str,
            *,
            strict: bool,
            label: str,
        ) -> None:
            t0 = time.time()
            missing, unexpected = load_state_dict_from_shards(
                module,
                prefixes[prefix_name],
                prefix_to_keys[prefix_name],
                weight_map,
                shard_tensor,
                strict=strict,
                progress=progress_bar.update,
            )
            materialize_meta_module(module, target_device, torch_dtype)
            module.eval()
            if missing:
                log(f"  [{label}] missing keys ({len(missing)}): {missing[:3]}...")
            if unexpected:
                log(f"  [{label}] unexpected keys ({len(unexpected)}): {unexpected[:3]}...")
            log(f"  [{label}] loaded on {target_device} ({time.time() - t0:.1f}s)")

        # 1) Qwen3-VL ----------------------------------------------------
        log("\n[1/4] Qwen3-VL")
        qwen3_hf_config = _hf_config_from_dict(config["qwen3_vl_config"])
        with torch.device("meta"):
            try:
                qwen3_model = Qwen3VLForConditionalGeneration(
                    qwen3_hf_config, attn_implementation=attn_implementation
                )
                log(f"  attn_implementation={attn_implementation}")
            except Exception as exc:
                log(
                    f"  [warn] {attn_implementation} unavailable ({exc}); "
                    "falling back to default attention"
                )
                qwen3_model = Qwen3VLForConditionalGeneration(qwen3_hf_config)
        load_component(
            qwen3_model, "qwen3_vl", device_map_obj.qwen3_vl, strict=False, label="Qwen3-VL"
        )
        fix_qwen3_rotary_inv_freq(qwen3_model, device_map_obj.qwen3_vl)
        # Crucial: lm_head must NOT be tied with embed when tie_word_embeddings=False,
        # otherwise lm_head is overwritten and the model produces gibberish.
        if getattr(qwen3_hf_config, "tie_word_embeddings", False):
            qwen3_model.tie_weights()
        else:
            lh = qwen3_model.lm_head.weight
            emb = qwen3_model.get_input_embeddings().weight
            if lh.data_ptr() == emb.data_ptr():
                log("  [warn] lm_head shares storage with embed despite tie_word_embeddings=False")

        try:
            qwen3_model.generation_config = GenerationConfig.from_pretrained(model_path)
        except Exception as exc:
            log(f"  [warn] generation_config not loaded: {exc}")

        qwen3_tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, fix_mistral_regex=True
        )
        try:
            from transformers import Qwen3VLProcessor  # noqa: PLC0415 - lazy import

            qwen3_processor = Qwen3VLProcessor.from_pretrained(
                model_path, trust_remote_code=True, fix_mistral_regex=True
            )
            ip = qwen3_processor.image_processor
            ip.min_pixels = 256 * 28 * 28
            ip.max_pixels = 1280 * 28 * 28
        except Exception as exc:
            log(f"  [warn] processor unavailable ({exc}); using tokenizer only")
            qwen3_processor = qwen3_tokenizer

        gen_drop_idx = compute_drop_idx(qwen3_tokenizer, QWEN3_T2I_TEMPLATE)
        edit_drop_idx = compute_drop_idx(qwen3_tokenizer, QWEN3_EDIT_TEMPLATE) - 3
        log(f"  drop_idx: gen={gen_drop_idx} edit={edit_drop_idx}")

        # 2) Alignment layer --------------------------------------------
        log("\n[2/4] AlignmentLayer")
        align_cfg = config.get("alignment_layer") or config.get("alignment_mlp", {})
        align_type = align_cfg.get("type", "mlp")
        align_hidden = align_cfg.get("hidden_dim")
        with torch.device("meta"):
            alignment_layer = AlignmentLayer(
                input_dim=align_cfg.get("input_dim", 5120),
                output_dim=align_cfg.get("output_dim", 3584),
                hidden_dim=align_hidden,
                layer_type=align_type,
            )
        prefix_name = "alignment_layer" if "alignment_layer" in prefixes else "alignment_mlp"
        load_component(
            alignment_layer,
            prefix_name,
            device_map_obj.alignment_layer,
            strict=True,
            label="AlignmentLayer",
        )

        # 3) DiT (transformer) ------------------------------------------
        log("\n[3/4] DiT (Qwen-Image transformer)")
        transformer = _build_from_config(
            QwenImageTransformer2DModel, config["transformer_config"]
        )
        dit_prefix = "transformer" if "transformer" in prefixes else "dit"
        load_component(
            transformer, dit_prefix, device_map_obj.transformer, strict=True, label="DiT"
        )
        fix_qwen_image_rope_freqs(transformer, device_map_obj.transformer)

        # 4) VAE --------------------------------------------------------
        log("\n[4/4] VAE")
        vae = _build_from_config(AutoencoderKLQwenImage, config["vae_config"])
        load_component(vae, "vae", device_map_obj.vae, strict=True, label="VAE")

        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler_config"])

        progress_bar.close()

        for h in shard_handles.values():
            del h
        shard_handles.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        log("\n" + "=" * 70)
        log(f"[S1-Omni-Image] ready ({time.time() - t_total:.1f}s)")
        log("=" * 70)

        instance = cls(
            qwen3_model=qwen3_model,
            qwen3_tokenizer=qwen3_tokenizer,
            qwen3_processor=qwen3_processor,
            alignment_layer=alignment_layer,
            transformer=transformer,
            vae=vae,
            scheduler=scheduler,
            config=config,
            device=device,
        )
        instance.gen_drop_idx = gen_drop_idx
        instance.edit_drop_idx = edit_drop_idx

        def _resolve_token_id(token: str) -> int | None:
            tid = qwen3_tokenizer.convert_tokens_to_ids(token)
            unk = getattr(qwen3_tokenizer, "unk_token_id", None)
            if tid is None or tid < 0 or (unk is not None and tid == unk):
                return None
            return tid

        instance.image_gen_token_id = _resolve_token_id("<image_gen>")
        instance.image_edit_token_id = _resolve_token_id("<image_edit>")
        log(
            f"  routing tokens: <image_gen>={instance.image_gen_token_id} "
            f"<image_edit>={instance.image_edit_token_id}"
        )
        return instance

    # ------------------------------------------------------------------ #
    # Public inference                                                   #
    # ------------------------------------------------------------------ #

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "auto",
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        do_sample: bool | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        true_cfg_scale: float | None = None,
        seed: int | None = None,
        **_kwargs,
    ) -> dict[str, Any]:
        """Run end-to-end multimodal inference with automatic routing.

        ``messages`` follows the OpenAI Chat Completion format.

        The Qwen3-VL backbone first produces the assistant reply. The next
        action is then chosen from the special tokens it emitted:

        * ``<image_gen>``  → text-to-image synthesis.
        * ``<image_edit>`` → image editing (requires an input image).
        * neither          → a plain text reply (no diffusion is run).

        ``mode`` overrides the routing:

        * ``"auto"`` (default) – route by the emitted special tokens.
        * ``"t2i"``            – always run text-to-image.
        * ``"edit"``           – always run image editing (requires an image).
        * ``"chat"``           – never run diffusion; return text only.

        Returns a dict with keys:

        * ``type``    – ``"image"`` or ``"text"``.
        * ``task``    – ``"t2i"`` / ``"edit"`` / ``"chat"``.
        * ``content`` – assistant text from Qwen3-VL.
        * ``image``   – PIL ``Image.Image`` (``None`` for text replies).
        """
        d = self.defaults
        max_new_tokens = max_new_tokens or d.max_new_tokens
        temperature = d.temperature if temperature is None else temperature
        top_p = d.top_p if top_p is None else top_p
        do_sample = d.do_sample if do_sample is None else do_sample
        height = height or d.height
        width = width or d.width
        num_inference_steps = num_inference_steps or d.num_inference_steps
        guidance_scale = d.guidance_scale if guidance_scale is None else guidance_scale
        true_cfg_scale = d.true_cfg_scale if true_cfg_scale is None else true_cfg_scale
        seed = d.seed if seed is None else seed

        user_prompt = self._extract_user_text(messages)
        input_images = self._extract_images(messages)
        has_input_image = bool(input_images)

        # The chat template (and thus drop_idx) depends only on whether the
        # user attached an image, not on the routed task.
        template = QWEN3_EDIT_TEMPLATE if has_input_image else QWEN3_T2I_TEMPLATE
        drop_idx = self.edit_drop_idx if has_input_image else self.gen_drop_idx

        output_ids, prompt_len = self._generate_output_ids(
            user_prompt=user_prompt,
            template=template,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            edit_images=input_images if has_input_image else None,
        )
        generated_text = self.qwen3_tokenizer.decode(
            output_ids[0][prompt_len:], skip_special_tokens=True
        ).strip()

        task = self._route(mode, output_ids, has_input_image)

        if task == "chat":
            return {
                "type": "text",
                "task": "chat",
                "content": generated_text,
                "image": None,
            }

        prompt_embeds, prompt_embeds_mask = self._encode_output_ids(output_ids, drop_idx)

        if task == "edit":
            image = self._image_editing(
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_embeds_mask,
                images=input_images,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=true_cfg_scale,
                seed=seed,
            )
        else:
            image = self._text_to_image(
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_embeds_mask,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=true_cfg_scale,
                seed=seed,
            )

        del prompt_embeds, prompt_embeds_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {"type": "image", "task": task, "content": generated_text, "image": image}

    def _route(
        self, mode: str, output_ids: torch.Tensor, has_input_image: bool
    ) -> str:
        """Pick the task (``"t2i"`` / ``"edit"`` / ``"chat"``) for a generation.

        ``mode`` other than ``"auto"`` forces the task. In ``"auto"`` mode the
        decision is driven by the ``<image_gen>`` / ``<image_edit>`` tokens the
        LM emitted; absent both, the reply is treated as plain text.
        """
        if mode == "t2i":
            return "t2i"
        if mode == "edit":
            if not has_input_image:
                raise ValueError("mode='edit' requires an input image")
            return "edit"
        if mode == "chat":
            return "chat"
        if mode != "auto":
            raise ValueError(
                f"Unknown mode={mode!r}; expected 'auto', 't2i', 'edit' or 'chat'"
            )

        ids = output_ids[0].tolist()
        wants_edit = (
            self.image_edit_token_id is not None and self.image_edit_token_id in ids
        )
        wants_gen = (
            self.image_gen_token_id is not None and self.image_gen_token_id in ids
        )
        if wants_edit and has_input_image:
            return "edit"
        if wants_gen or wants_edit:
            # An image was requested but no source image is available to edit;
            # fall back to text-to-image.
            return "t2i"
        return "chat"

    def generate_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "auto",
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        do_sample: bool | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        true_cfg_scale: float | None = None,
        seed: int | None = None,
        **_kwargs,
    ) -> Iterator[dict[str, Any]]:
        """Streaming variant of :meth:`generate`.

        Yields event dicts as the reply is produced:

        * ``{"type": "delta", "text": str}`` – incremental assistant text.
        * ``{"type": "image_start", "task": str}`` – text finished, diffusion
          is about to run (image tasks only).
        * ``{"type": "image", "task": str, "content": str, "image": Image}`` –
          the final image.
        * ``{"type": "text", "task": "chat", "content": str}`` – text-only reply
          (no diffusion).

        Routing follows :meth:`generate` exactly.
        """
        d = self.defaults
        max_new_tokens = max_new_tokens or d.max_new_tokens
        temperature = d.temperature if temperature is None else temperature
        top_p = d.top_p if top_p is None else top_p
        do_sample = d.do_sample if do_sample is None else do_sample
        height = height or d.height
        width = width or d.width
        num_inference_steps = num_inference_steps or d.num_inference_steps
        true_cfg_scale = d.true_cfg_scale if true_cfg_scale is None else true_cfg_scale
        seed = d.seed if seed is None else seed

        user_prompt = self._extract_user_text(messages)
        input_images = self._extract_images(messages)
        has_input_image = bool(input_images)
        template = QWEN3_EDIT_TEMPLATE if has_input_image else QWEN3_T2I_TEMPLATE
        drop_idx = self.edit_drop_idx if has_input_image else self.gen_drop_idx

        streamer = TextIteratorStreamer(
            self.qwen3_tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        holder: dict[str, Any] = {}

        def _worker() -> None:
            try:
                output_ids, _ = self._generate_output_ids(
                    user_prompt=user_prompt,
                    template=template,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=do_sample,
                    edit_images=input_images if has_input_image else None,
                    streamer=streamer,
                )
                holder["output_ids"] = output_ids
            except Exception as exc:  # noqa: BLE001 - surfaced to the consumer
                holder["error"] = exc
            finally:
                # Guarantee the consumer's ``for`` loop terminates even if
                # ``generate`` raised before emitting the stop signal.
                streamer.end()

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

        text_accum = ""
        for chunk in streamer:
            if chunk:
                text_accum += chunk
                yield {"type": "delta", "text": chunk}
        worker.join()

        if "error" in holder:
            raise holder["error"]
        output_ids = holder["output_ids"]

        content = text_accum.strip()
        task = self._route(mode, output_ids, has_input_image)
        if task == "chat":
            yield {"type": "text", "task": "chat", "content": content}
            return

        yield {"type": "image_start", "task": task}

        prompt_embeds, prompt_embeds_mask = self._encode_output_ids(output_ids, drop_idx)
        if task == "edit":
            image = self._image_editing(
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_embeds_mask,
                images=input_images,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=true_cfg_scale,
                seed=seed,
            )
        else:
            image = self._text_to_image(
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_embeds_mask,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=true_cfg_scale,
                seed=seed,
            )

        del prompt_embeds, prompt_embeds_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        yield {"type": "image", "task": task, "content": content, "image": image}

    # ------------------------------------------------------------------ #
    # Encoding (Qwen3-VL → DiT condition)                                #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _forward_qwen3_with_alignment(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Qwen3-VL backbone + alignment layer."""
        if pixel_values is not None:
            out = self.qwen3_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True,
            )
            last_hidden = (
                out.hidden_states[-1]
                if hasattr(out, "hidden_states") and out.hidden_states
                else out.last_hidden_state
            )
        else:
            last_hidden = forward_qwen3(self.qwen3_model, input_ids, attention_mask)

        align_dtype = next(self.alignment_layer.parameters()).dtype
        align_device = next(self.alignment_layer.parameters()).device
        return self.alignment_layer(last_hidden.to(device=align_device, dtype=align_dtype))

    @torch.no_grad()
    def _generate_output_ids(
        self,
        *,
        user_prompt: str,
        template: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool,
        edit_images: list[Image.Image] | None,
        streamer: Any | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Render the template and produce the assistant reply.

        Returns the full ``output_ids`` (prompt + generation) and the prompt
        length. ``streamer`` is forwarded for token-level streaming.
        """
        text = [template.format(user_prompt)]
        has_images = bool(edit_images)

        if has_images:
            imgs = [resize_for_encoder(img) for img in edit_images]
            inputs = self.qwen3_processor(
                text=text, images=imgs, padding=True, return_tensors="pt"
            ).to(self.qwen3_model.device)
        else:
            inputs = self.qwen3_tokenizer(
                text, return_tensors="pt", padding=True
            ).to(self.qwen3_model.device)

        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = dict(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )
        if has_images:
            gen_kwargs["pixel_values"] = inputs["pixel_values"]
            gen_kwargs["image_grid_thw"] = inputs.get("image_grid_thw")
        if streamer is not None:
            gen_kwargs["streamer"] = streamer

        output_ids = self.qwen3_model.generate(**gen_kwargs)
        return output_ids, prompt_len

    @torch.no_grad()
    def _encode_output_ids(
        self, output_ids: torch.Tensor, drop_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the DiT conditioning from the generated sequence.

        The ``[drop_idx : valid_len]`` slice drops the template prefix and keeps
        the user prompt plus the generated reply.
        """
        full_mask = torch.ones_like(output_ids)
        aligned = self._forward_qwen3_with_alignment(output_ids, full_mask)

        valid_len = int(full_mask[0].sum().item())
        if drop_idx >= valid_len:
            drop_idx = 0

        feat = aligned[0, drop_idx:valid_len, :].unsqueeze(0)
        n_tokens = feat.size(1)
        if n_tokens <= 0:
            raise ValueError(
                f"Empty DiT conditioning: drop_idx={drop_idx}, valid_len={valid_len}"
            )

        target_device = next(self.transformer.parameters()).device
        target_dtype = next(self.transformer.parameters()).dtype
        feat = feat.to(device=target_device, dtype=target_dtype)
        mask = torch.ones(1, n_tokens, dtype=torch.long, device=target_device)
        return feat, mask

    @torch.inference_mode()
    def _encode_negative_prompt(
        self,
        device: torch.device,
        dtype: torch.dtype,
        template: str | None = None,
        drop_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Negative-CFG conditioning: empty user prompt through the same template."""
        template = template or QWEN3_T2I_TEMPLATE
        drop_idx = drop_idx if drop_idx is not None else self.gen_drop_idx

        neg_text = template.format("")
        inputs = self.qwen3_tokenizer(
            neg_text,
            padding=True,
            truncation=True,
            max_length=4096,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.qwen3_model.device)
        attention_mask = inputs["attention_mask"].to(self.qwen3_model.device)

        aligned = self._forward_qwen3_with_alignment(input_ids, attention_mask)

        valid_len = int(attention_mask[0].sum().item())
        if drop_idx >= valid_len:
            drop_idx = 0
        features = aligned[:, drop_idx:valid_len, :]
        mask = torch.ones(1, features.size(1), dtype=torch.long, device=features.device)

        target_device = next(self.transformer.parameters()).device
        return features.to(target_device).to(dtype), mask.to(target_device)

    # ------------------------------------------------------------------ #
    # Diffusion: text-to-image                                           #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def _text_to_image(
        self,
        *,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        height: int,
        width: int,
        num_inference_steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Image.Image:
        device = prompt_embeds.device
        dtype = prompt_embeds.dtype

        do_cfg = true_cfg_scale > 1.0
        height = (height // 16) * 16
        width = (width // 16) * 16

        if do_cfg:
            neg_embeds, neg_mask = self._encode_negative_prompt(
                device, dtype, template=QWEN3_T2I_TEMPLATE, drop_idx=self.gen_drop_idx
            )
            neg_txt_seq_lens = neg_mask.sum(dim=1).tolist()

        latent_height = 2 * (height // (self.vae_scale_factor * 2))
        latent_width = 2 * (width // (self.vae_scale_factor * 2))
        num_channels_latents = 16

        latents = randn_tensor(
            (1, 1, num_channels_latents, latent_height, latent_width),
            device=device,
            dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        latents = pack_latents(latents, 1, num_channels_latents, latent_height, latent_width)

        mu = calculate_shift(latents.shape[1])
        self.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
        timesteps = self.scheduler.timesteps

        img_shapes = [[(1, latent_height // 2, latent_width // 2)]]
        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist()

        for t in timesteps:
            timestep = t.expand(latents.shape[0]) / 1000.0
            noise_pred_pos = self.transformer(
                hidden_states=latents,
                timestep=timestep,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                encoder_hidden_states_mask=prompt_embeds_mask,
                txt_seq_lens=txt_seq_lens,
                img_shapes=img_shapes,
                return_dict=False,
            )[0]

            if do_cfg:
                noise_pred_neg = self.transformer(
                    hidden_states=latents,
                    timestep=timestep,
                    guidance=None,
                    encoder_hidden_states=neg_embeds,
                    encoder_hidden_states_mask=neg_mask,
                    txt_seq_lens=neg_txt_seq_lens,
                    img_shapes=img_shapes,
                    return_dict=False,
                )[0]
                noise_pred = noise_pred_neg + true_cfg_scale * (
                    noise_pred_pos - noise_pred_neg
                )
            else:
                noise_pred = noise_pred_pos

            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = unpack_latents(latents, height, width, self.vae_scale_factor)
        return self._decode_latents(latents)

    # ------------------------------------------------------------------ #
    # Diffusion: image editing (zero_cond_t)                             #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def _dit_forward_zero_cond_t(
        self,
        *,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list,
        txt_seq_lens: list,
        output_seq_len: int,
    ) -> torch.Tensor:
        """Custom DiT forward that implements ``zero_cond_t`` modulation.

        Output tokens are modulated with the real timestep (index 0); conditioning-image tokens
        are modulated with ``timestep=0`` (index 1). Text always uses the real
        timestep, and so does ``norm_out``.
        """
        dit = self.transformer

        hidden_states = dit.img_in(hidden_states)
        encoder_hidden_states = dit.txt_norm(encoder_hidden_states)
        encoder_hidden_states = dit.txt_in(encoder_hidden_states)

        timestep_doubled = torch.cat([timestep, timestep * 0], dim=0).to(hidden_states.dtype)
        temb_doubled = dit.time_text_embed(timestep_doubled, hidden_states)
        temb_real = temb_doubled[0:1]

        n_output = prod(img_shapes[0][0])
        n_cond = sum(prod(s) for s in img_shapes[0][1:])
        modulate_index = torch.tensor(
            [[0] * n_output + [1] * n_cond],
            device=hidden_states.device,
            dtype=torch.int,
        )

        image_rotary_emb = dit.pos_embed(
            img_shapes, txt_seq_lens, device=hidden_states.device
        )

        for block in dit.transformer_blocks:
            img_mod1, img_mod2 = block.img_mod(temb_doubled).chunk(2, dim=-1)
            txt_mod1, txt_mod2 = block.txt_mod(temb_real).chunk(2, dim=-1)

            img_normed = block.img_norm1(hidden_states)
            img_modulated, img_gate = _modulate_with_index(img_normed, img_mod1, modulate_index)

            txt_normed = block.txt_norm1(encoder_hidden_states)
            txt_modulated, txt_gate = _modulate_simple(txt_normed, txt_mod1)

            img_attn_out, txt_attn_out = block.attn(
                hidden_states=img_modulated,
                encoder_hidden_states=txt_modulated,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                image_rotary_emb=image_rotary_emb,
            )
            hidden_states = hidden_states + img_gate * img_attn_out
            encoder_hidden_states = encoder_hidden_states + txt_gate * txt_attn_out

            img_normed2 = block.img_norm2(hidden_states)
            img_modulated2, img_gate2 = _modulate_with_index(
                img_normed2, img_mod2, modulate_index
            )
            hidden_states = hidden_states + img_gate2 * block.img_mlp(img_modulated2)

            txt_normed2 = block.txt_norm2(encoder_hidden_states)
            txt_modulated2, txt_gate2 = _modulate_simple(txt_normed2, txt_mod2)
            encoder_hidden_states = (
                encoder_hidden_states + txt_gate2 * block.txt_mlp(txt_modulated2)
            )
            if encoder_hidden_states.dtype == torch.float16:
                encoder_hidden_states = encoder_hidden_states.clamp(min=-65504, max=65504)

        hidden_states = dit.norm_out(hidden_states, temb_real)
        output = dit.proj_out(hidden_states)
        return output[:, :output_seq_len]

    @torch.inference_mode()
    def _image_editing(
        self,
        *,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        images: list[Image.Image],
        height: int,
        width: int,
        num_inference_steps: int,
        true_cfg_scale: float,  # noqa: ARG002 - kept for API parity
        seed: int,
    ) -> Image.Image:
        device = prompt_embeds.device
        dtype = prompt_embeds.dtype
        vae_device = next(self.vae.parameters()).device

        input_image = images[0].resize((width, height))
        image_tensor = self.image_processor.preprocess(input_image).to(
            device=vae_device, dtype=dtype
        )

        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(2)
            image_latents = self.vae.encode(image_tensor).latent_dist.sample()
            image_latents = self._normalise_latents(image_latents, image_latents.dtype)
            image_latents = image_latents[:, :, 0]
        image_latents = image_latents.to(device)

        latent_height = 2 * (height // (self.vae_scale_factor * 2))
        latent_width = 2 * (width // (self.vae_scale_factor * 2))
        num_channels_latents = 16

        image_latents_packed = pack_latents(
            image_latents, 1, num_channels_latents, latent_height, latent_width
        )
        noise_latents = randn_tensor(
            (1, 1, num_channels_latents, latent_height, latent_width),
            device=device,
            dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        noise_latents_packed = pack_latents(
            noise_latents, 1, num_channels_latents, latent_height, latent_width
        )
        output_seq_len = noise_latents_packed.shape[1]

        mu = calculate_shift(output_seq_len)
        self.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
        timesteps = self.scheduler.timesteps

        latents = noise_latents_packed
        img_h = latent_height // 2
        img_w = latent_width // 2
        img_shapes = [[(1, img_h, img_w), (1, img_h, img_w)]]
        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist()

        for t in timesteps:
            timestep = t.expand(latents.shape[0]) / 1000.0
            latent_model_input = torch.cat([latents, image_latents_packed], dim=1)
            noise_pred = self._dit_forward_zero_cond_t(
                hidden_states=latent_model_input,
                encoder_hidden_states=prompt_embeds,
                encoder_hidden_states_mask=prompt_embeds_mask,
                timestep=timestep,
                img_shapes=img_shapes,
                txt_seq_lens=txt_seq_lens,
                output_seq_len=output_seq_len,
            )
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = unpack_latents(latents, height, width, self.vae_scale_factor)
        return self._decode_latents(latents)

    # ------------------------------------------------------------------ #
    # VAE decode + helpers                                               #
    # ------------------------------------------------------------------ #

    def _normalise_latents(
        self, latents: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, dtype)
        )
        latents_std = (
            torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, dtype)
        )
        return (latents - latents_mean) / latents_std

    def _denormalise_latents(self, latents: torch.Tensor) -> torch.Tensor:
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        inv_std = (
            1.0
            / torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        return latents / inv_std + latents_mean

    @torch.inference_mode()
    def _decode_latents(self, latents: torch.Tensor) -> Image.Image:
        vae_device = next(self.vae.parameters()).device
        if latents.device != vae_device:
            latents = latents.to(vae_device)
        if latents.dim() == 4:
            latents = latents.unsqueeze(2)

        latents = self._denormalise_latents(latents)
        image = self.vae.decode(latents, return_dict=False)[0]
        if image.dim() == 5:
            image = image[:, :, 0]
        return self.image_processor.postprocess(image, output_type="pil")[0]

    # ------------------------------------------------------------------ #
    # Message helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_user_text(messages: list[dict[str, Any]]) -> str:
        """Return the text from the most recent user message."""
        user_text = ""
        for msg in messages:
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            if isinstance(content, str):
                user_text = content
            elif isinstance(content, list):
                parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                user_text = "".join(parts)
        return user_text.strip()

    @staticmethod
    def _extract_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
        """Collect every PIL/path image in ``messages`` (in order)."""
        images: list[Image.Image] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        images.append(load_image(item["image"]))
            elif isinstance(content, dict) and content.get("type") == "image":
                images.append(load_image(content["image"]))
        return images


# --------------------------------------------------------------------------- #
# Internal helpers                                                            #
# --------------------------------------------------------------------------- #

def _hf_config_from_dict(cfg: dict):
    """Build a ``transformers`` config from a plain dict (write to tmpdir)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        return AutoConfig.from_pretrained(tmpdir, trust_remote_code=True)


def _build_from_config(cls, cfg: dict):
    """Build a diffusers model on the meta device from a plain config dict."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        loaded = cls.load_config(tmpdir)
    with torch.device("meta"):
        return cls.from_config(loaded)


__all__ = ["S1OmniImageModel", "GenerationDefaults", "DeviceMap"]
