"""
S1-Omni-Image: A Unified Multimodal Model for Scientific Image Understanding and Generation

Loads all model weights from a single directory and provides a unified inference interface.
"""

import json
import os
import tempfile, time as _time
import time as _time
import torch
import torch.nn as nn

from PIL import Image
from safetensors.torch import load_file
from transformers import Qwen3VLProcessor
from collections import OrderedDict
from math import prod
from typing import Any, Dict, List, Optional, Tuple
from transformers import AutoConfig as HFAutoConfig, GenerationConfig

from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImageTransformer2DModel,
)
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor
from transformers import (
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
)

from utils import (
    calculate_shift,
    find_target_content,
    forward_qwen3,
    load_image,
    pack_latents,
    unpack_latents,
    EDIT_TEMPLATE,
    EDIT_DROP_IDX,
    T2I_TEMPLATE,
    T2I_DROP_IDX,
)


# ============================================================
# zero_cond_t modulation helpers (for image editing)
# ============================================================

def _modulate_with_index(x, mod_params, index):
    """Per-token modulation with timestep index selection."""
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    shift_0, shift_1 = shift[0:1], shift[1:2]
    scale_0, scale_1 = scale[0:1], scale[1:2]
    gate_0, gate_1 = gate[0:1], gate[1:2]

    idx = index.unsqueeze(-1)
    s = torch.where(idx == 0, shift_0.unsqueeze(1), shift_1.unsqueeze(1))
    sc = torch.where(idx == 0, scale_0.unsqueeze(1), scale_1.unsqueeze(1))
    g = torch.where(idx == 0, gate_0.unsqueeze(1), gate_1.unsqueeze(1))

    return x * (1 + sc) + s, g


def _modulate_simple(x, mod_params):
    """Standard modulation (no index)."""
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)


# ============================================================
# AlignmentLayer: Qwen3-VL hidden_dim -> DiT hidden_dim
# ============================================================

class AlignmentLayer(nn.Module):
    """Feature alignment layer. Supports linear / mlp / mlp_ln architectures."""

    def __init__(self, input_dim=4096, output_dim=3584, hidden_dim=None, layer_type='linear'):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == 'mlp_ln' and hidden_dim:
            self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
            self.ln1 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, output_dim, bias=True)
            self.ln2 = nn.LayerNorm(output_dim)
            self.act = nn.GELU()
        elif layer_type == 'mlp' and hidden_dim:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim, bias=True),
                nn.GELU(),
                nn.Linear(hidden_dim, output_dim, bias=True),
            )
        else:
            self.projection = nn.Linear(input_dim, output_dim, bias=True)

    def forward(self, x):
        if self.layer_type == 'mlp_ln':
            x = self.fc1(x)
            x = self.ln1(x)
            x = self.act(x)
            x = self.fc2(x)
            x = self.ln2(x)
            return x
        elif hasattr(self, 'net'):
            return self.net(x)
        return self.projection(x)


# ============================================================
# S1OmniImageModel
# ============================================================

class S1OmniImageModel:
    """
    S1-Omni-Image model.

    Loads all components from a single directory and provides
    a generate() interface for text, image generation, and image editing.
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
        device: str = 'cuda',
    ):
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
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)

        # Special tokens
        st = config.get('special_tokens', {})
        self.image_gen_start = st.get('image_gen_start', '<image_gen>')
        self.image_gen_end = st.get('image_gen_end', '</image_gen>')
        self.image_edit_start = st.get('image_edit_start', '<image_edit>')
        self.image_edit_end = st.get('image_edit_end', '</image_edit>')

        # Default generation config
        gen_cfg = config.get('generation', {})
        self.default_max_new_tokens = gen_cfg.get('max_new_tokens', 2048)
        self.default_temperature = gen_cfg.get('temperature', 0.7)
        self.default_top_p = gen_cfg.get('top_p', 0.9)

        # Default image generation config
        img_cfg = config.get('image_generation', {})
        self.default_height = img_cfg.get('default_height', 1024)
        self.default_width = img_cfg.get('default_width', 1024)
        self.default_num_inference_steps = img_cfg.get('num_inference_steps', 50)
        self.default_guidance_scale = img_cfg.get('guidance_scale', 1.0)
        self.default_true_cfg_scale = img_cfg.get('true_cfg_scale', 4.0)

        # System prompt is managed by chat_template.jinja
        self.system_prompt = None

        print(f"Model initialized on {device}")

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str = 'cuda',
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: Optional[Dict[str, str]] = None,
    ) -> 'S1OmniImageModel':
        """Load all model components from a single directory."""
        # Auto device placement for multi-GPU
        if device_map is None:
            num_gpus = torch.cuda.device_count()
            if num_gpus >= 2:
                device_map = {
                    "qwen3_vl": "cuda:0",
                    "alignment_layer": "cuda:1",
                    "transformer": "cuda:1",
                    "vae": "cuda:1",
                }
                print(f"[device_map] {num_gpus} GPUs detected, distributing components")
            else:
                device_map = {
                    "qwen3_vl": device,
                    "alignment_layer": device,
                    "transformer": device,
                    "vae": device,
                }

        for comp, dev in device_map.items():
            print(f"  {comp} -> {dev}")
        print("=" * 70)
        print(f"Loading S1-Omni-Image from {model_path}")
        print("=" * 70)

        # Load config
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        print("  config.json loaded")

        prefixes = config['prefixes']

        # Load weight index
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        with open(index_path, 'r') as f:
            index = json.load(f)
        weight_map = index['weight_map']
        print(f"  {len(weight_map)} tensors across {len(set(weight_map.values()))} shards")

        # Group keys by prefix
        prefix_to_keys: Dict[str, List[str]] = {name: [] for name in prefixes}
        for key in weight_map:
            for name, prefix in prefixes.items():
                if key.startswith(prefix):
                    prefix_to_keys[name].append(key)
                    break

        for name, keys in prefix_to_keys.items():
            print(f"  {name}: {len(keys)} tensors")

        # Load shard files
        shards_needed = set(weight_map.values())
        loaded_shards: Dict[str, dict] = {}

        print(f"\nLoading {len(shards_needed)} shard files...")
        for shard_file in sorted(shards_needed):
            shard_path = os.path.join(model_path, shard_file)
            print(f"  {shard_file}")
            loaded_shards[shard_file] = load_file(shard_path, device='cpu')

        def extract_state_dict(prefix_name: str) -> OrderedDict:
            prefix = prefixes[prefix_name]
            prefix_len = len(prefix)
            sd = OrderedDict()
            for key in prefix_to_keys[prefix_name]:
                shard_file = weight_map[key]
                tensor = loaded_shards[shard_file][key]
                original_key = key[prefix_len:]
                sd[original_key] = tensor
            return sd

        # ================================================================
        # [1/4] VLM
        # ================================================================
        print("\n[1/4] Loading VLM... (Maybe slowly, ~5mins)")
        qwen3_config_dict = config['qwen3_vl_config']
        qwen3_sd = extract_state_dict('qwen3_vl')

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_config_path = os.path.join(tmpdir, "config.json")
            with open(tmp_config_path, 'w') as f:
                json.dump(qwen3_config_dict, f)
            qwen3_hf_config = HFAutoConfig.from_pretrained(tmpdir, trust_remote_code=True)

        t_start = _time.time()
        print("  Initializing from config...")
        qwen3_model = Qwen3VLForConditionalGeneration(qwen3_hf_config)
        qwen3_model = qwen3_model.to(dtype=torch_dtype)
        print(f"  Created ({_time.time()-t_start:.1f}s)")

        t_start = _time.time()
        missing, unexpected = qwen3_model.load_state_dict(qwen3_sd, strict=False)
        if missing:
            print(f"  Warning: {len(missing)} missing keys")
        if unexpected:
            print(f"  Warning: {len(unexpected)} unexpected keys")
        del qwen3_sd
        qwen3_model.tie_weights()
        print(f"  Weights loaded ({_time.time()-t_start:.1f}s)")

        try:
            gen_config = GenerationConfig.from_pretrained(model_path)
            qwen3_model.generation_config = gen_config
        except Exception:
            pass

        qwen3_dev = device_map.get('qwen3_vl', device)
        t_start = _time.time()
        qwen3_model = qwen3_model.to(device=qwen3_dev).eval()
        print(f"  Qwen3-VL on {qwen3_dev} ({_time.time()-t_start:.1f}s)")

        print("  Loading tokenizer & processor...")
        qwen3_tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )

        
        try:
            qwen3_processor = Qwen3VLProcessor.from_pretrained(
                model_path, trust_remote_code=True
            )
            img_proc = qwen3_processor.image_processor
            img_proc.min_pixels = 256 * 28 * 28
            img_proc.max_pixels = 1280 * 28 * 28
        except Exception as e:
            print(f"  Warning: Failed to load processor, falling back to tokenizer ({e})")
            qwen3_processor = qwen3_tokenizer

        print(f"  Tokenizer vocab size: {len(qwen3_tokenizer)}")

        # ================================================================
        # [2/4] Alignment Module
        # ================================================================
        align_cfg = config.get('alignment_layer', config.get('alignment_mlp', {}))
        align_type = align_cfg.get('type', 'mlp')
        align_hidden = align_cfg.get('hidden_dim', None)
        print(f"\n[2/4] Loading Alignment Layer ({align_type})...")
        alignment_layer = AlignmentLayer(
            input_dim=align_cfg.get('input_dim', 4096),
            output_dim=align_cfg.get('output_dim', 3584),
            hidden_dim=align_hidden,
            layer_type=align_type,
        )
        if 'alignment_layer' in prefixes:
            align_sd = extract_state_dict('alignment_layer')
        else:
            align_sd = extract_state_dict('alignment_mlp')
        alignment_layer.load_state_dict(align_sd)
        del align_sd
        align_dev = device_map.get('alignment_layer', device_map.get('alignment_mlp', device))
        alignment_layer = alignment_layer.to(align_dev).to(torch_dtype).eval()

        in_dim = align_cfg.get('input_dim', 4096)
        out_dim = align_cfg.get('output_dim', 3584)
        dims_str = f"{in_dim} -> {align_hidden} -> {out_dim}" if align_hidden else f"{in_dim} -> {out_dim}"
        print(f"  AlignmentLayer ({align_type}) on {align_dev}: {dims_str}")

        # ================================================================
        # [3/4] DiT (Transformer)
        # ================================================================
        print("\n[3/4] Loading DiT module...")
        transformer_cfg = config['transformer_config']
        dit_sd = extract_state_dict('transformer')

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_config_path = os.path.join(tmpdir, "config.json")
            with open(tmp_config_path, 'w') as f:
                json.dump(transformer_cfg, f)
            dit_config = QwenImageTransformer2DModel.load_config(tmpdir)

        t_start = _time.time()
        transformer = QwenImageTransformer2DModel.from_config(dit_config)
        transformer.load_state_dict(dit_sd, strict=True)
        del dit_sd
        dit_dev = device_map.get('transformer', device)
        transformer = transformer.to(device=dit_dev, dtype=torch_dtype).eval()
        print(f"  DiT on {dit_dev} ({_time.time()-t_start:.1f}s)")

        # ================================================================
        # [4/4] VAE
        # ================================================================
        print("\n[4/4] Loading VAE...")
        vae_cfg = config['vae_config']
        vae_sd = extract_state_dict('vae')

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_config_path = os.path.join(tmpdir, "config.json")
            with open(tmp_config_path, 'w') as f:
                json.dump(vae_cfg, f)
            vae_config = AutoencoderKLQwenImage.load_config(tmpdir)

        t_start = _time.time()
        vae = AutoencoderKLQwenImage.from_config(vae_config)
        vae.load_state_dict(vae_sd, strict=True)
        del vae_sd
        vae_dev = device_map.get('vae', device)
        vae = vae.to(device=vae_dev, dtype=torch_dtype).eval()
        print(f"  VAE on {vae_dev} ({_time.time()-t_start:.1f}s)")

        # ================================================================
        # Scheduler
        # ================================================================
        scheduler_cfg = config['scheduler_config']
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)

        del loaded_shards
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("\n" + "=" * 70)
        print("All components loaded successfully.")
        print("=" * 70)

        return cls(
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

    # ================================================================
    # Public API
    # ================================================================

    def generate(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        true_cfg_scale: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Unified generation interface.

        Returns:
            dict with 'type' ('text' or 'image'), 'content' (str),
            and optionally 'image' (PIL.Image).
        """
        system_prompt = system_prompt if system_prompt else None
        max_new_tokens = max_new_tokens or self.default_max_new_tokens
        temperature = temperature if temperature is not None else self.default_temperature
        top_p = top_p if top_p is not None else self.default_top_p
        height = height or self.default_height
        width = width or self.default_width
        num_inference_steps = num_inference_steps or self.default_num_inference_steps
        guidance_scale = guidance_scale if guidance_scale is not None else self.default_guidance_scale
        true_cfg_scale = true_cfg_scale if true_cfg_scale is not None else self.default_true_cfg_scale

        input_images = self._extract_images_from_messages(messages)
        has_input_image = len(input_images) > 0

        # Step 1: Autoregressive text generation
        full_text = self._generate_text(
            messages=messages,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
        )

        assistant_marker = "<|im_start|>assistant\n"
        if assistant_marker in full_text:
            last_pos = full_text.rfind(assistant_marker)
            assistant_response = full_text[last_pos + len(assistant_marker):]
        else:
            assistant_response = full_text

        is_text2image = self.image_gen_start in assistant_response and self.image_gen_end in assistant_response
        is_image_edit = self.image_edit_start in assistant_response and self.image_edit_end in assistant_response
        should_generate_image = is_text2image or is_image_edit

        if should_generate_image:
            tag = "image_gen" if is_text2image else "image_edit"
            print(f"  Detected <{tag}> tag, starting image pipeline...")

            # Step 2: Second forward pass for conditioning
            edit_images_for_encode = input_images if (is_image_edit and has_input_image) else None
            prompt_embeds, prompt_embeds_mask = self._extract_hidden_states(
                full_text, edit_images=edit_images_for_encode
            )

            # Step 3: Diffusion
            if is_image_edit and has_input_image:
                image = self._image_editing(
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask,
                    images=input_images,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    true_cfg_scale=true_cfg_scale,
                )
            else:
                image = self._text_to_image(
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    true_cfg_scale=true_cfg_scale,
                )

            clean_text = assistant_response.replace('<|im_end|>', '').strip()
            del prompt_embeds, prompt_embeds_mask
            torch.cuda.empty_cache()

            return {
                'type': 'image',
                'content': clean_text,
                'image': image,
            }
        else:
            clean_text = assistant_response.replace('<|im_end|>', '').strip()
            torch.cuda.empty_cache()

            return {
                'type': 'text',
                'content': clean_text,
            }

    # ================================================================
    # Internal methods
    # ================================================================

    def _generate_text(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool,
    ) -> str:
        """Autoregressive text generation with Qwen3-VL."""
        

        chat_messages = []
        images_for_processor = []

        if system_prompt is not None:
            chat_messages.append({"role": "system", "content": system_prompt})

        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')

            if isinstance(content, list):
                qwen_content = []
                for item in content:
                    if isinstance(item, dict):
                        if item.get('type') == 'text':
                            qwen_content.append({"type": "text", "text": item.get('text', '')})
                        elif item.get('type') == 'image':
                            img = item.get('image')
                            if img is not None:
                                images_for_processor.append(img)
                                qwen_content.append({"type": "image"})
                chat_messages.append({"role": role, "content": qwen_content if qwen_content else ""})
            else:
                chat_messages.append({"role": role, "content": content})

        has_images = len(images_for_processor) > 0

        text = self.qwen3_tokenizer.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True
        )

        t0 = _time.time()
        if has_images:
            inputs = self.qwen3_processor(
                text=[text],
                images=images_for_processor,
                padding=True,
                return_tensors="pt",
                min_pixels=256 * 28 * 28,
                max_pixels=1280 * 28 * 28,
            ).to(self.qwen3_model.device)
        else:
            inputs = self.qwen3_processor(
                text=[text], padding=True, return_tensors="pt"
            ).to(self.qwen3_model.device)

        print(f"  Generating (max_tokens={max_new_tokens}, temp={temperature})...")
        with torch.no_grad():
            output_ids = self.qwen3_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
            )
        print(f"  Generation done ({_time.time()-t0:.1f}s)")

        full_text = self.qwen3_processor.batch_decode(
            output_ids, skip_special_tokens=False
        )[0]

        return full_text

    @torch.no_grad()
    def _extract_hidden_states(
        self,
        full_text: str,
        max_sequence_length: int = 2048,
        edit_images: Optional[List[Image.Image]] = None,
        debug: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Second forward pass: extract tag content, wrap with DiT template,
        encode through VLM, and project via AlignmentLayer.
        """

        # Extract content from tags
        info = find_target_content(full_text)
        if info is None:
            raise ValueError("No image_gen/image_edit tag found in generated text")
        content, _, _, tag_type = info

        # Select template and drop index
        has_images = edit_images is not None and len(edit_images) > 0
        is_edit = tag_type == 'image_edit' or has_images

        if is_edit:
            template = EDIT_TEMPLATE
            drop_idx = EDIT_DROP_IDX
        else:
            template = T2I_TEMPLATE
            drop_idx = T2I_DROP_IDX

        if has_images:
            img_prompt = "".join(
                f"Picture {i+1}: <|vision_start|><|image_pad|><|vision_end|>"
                for i in range(len(edit_images))
            )
            wrapped_text = template.format(img_prompt + content)
        else:
            wrapped_text = template.format(content)

        mode = "edit" if is_edit else "t2i"
        print(f"  Encoding ({mode}, drop={drop_idx})...")

        # Forward pass
        t0 = _time.time()

        if has_images:
            inputs = self.qwen3_processor(
                text=[wrapped_text],
                images=edit_images,
                padding=True,
                return_tensors="pt",
                min_pixels=256 * 28 * 28,
                max_pixels=1280 * 28 * 28,
            ).to(self.qwen3_model.device)

            out = self.qwen3_model(
                **inputs,
                output_hidden_states=True,
            )
            hidden = out.hidden_states[-1] if hasattr(out, 'hidden_states') else out[0]
            attention_mask = inputs['attention_mask']
        else:
            inputs = self.qwen3_tokenizer(
                wrapped_text, padding=True, truncation=True, max_length=4096, return_tensors="pt"
            )
            input_ids = inputs['input_ids'].to(self.qwen3_model.device)
            attention_mask = inputs['attention_mask'].to(self.qwen3_model.device)

            hidden = forward_qwen3(self.qwen3_model, input_ids, attention_mask)

        print(f"  Forward pass done ({_time.time()-t0:.1f}s)")

        # Drop prefix tokens and extract valid region
        valid_len = int(attention_mask[0].sum().item())
        if drop_idx >= valid_len:
            drop_idx = 0
        features = hidden[:, drop_idx:valid_len, :]
        n_tokens = features.size(1)

        # Alignment projection
        align_dtype = next(self.alignment_layer.parameters()).dtype
        align_device = next(self.alignment_layer.parameters()).device

        if features.dtype != align_dtype:
            features = features.to(align_dtype)
        if features.device != align_device:
            features = features.to(align_device)

        aligned = self.alignment_layer(features)
        mask = torch.ones(1, n_tokens, dtype=torch.long, device=aligned.device)

        if n_tokens > max_sequence_length:
            aligned = aligned[:, :max_sequence_length, :]
            mask = mask[:, :max_sequence_length]

        target_device = next(self.transformer.parameters()).device
        if aligned.device != target_device:
            aligned = aligned.to(target_device)
            mask = mask.to(target_device)

        print(f"  Aligned embeddings: {aligned.shape}")

        return aligned, mask

    @torch.inference_mode()
    def _encode_negative_prompt(self, device, dtype, template=None, drop_idx=None):
        """Encode empty negative prompt for classifier-free guidance."""
        template = template or T2I_TEMPLATE
        drop_idx = drop_idx if drop_idx is not None else T2I_DROP_IDX

        neg_text = template.format("")
        inputs = self.qwen3_tokenizer(
            neg_text, padding=True, truncation=True, max_length=4096, return_tensors="pt"
        )
        input_ids = inputs['input_ids'].to(self.qwen3_model.device)
        attention_mask = inputs['attention_mask'].to(self.qwen3_model.device)

        hidden = forward_qwen3(self.qwen3_model, input_ids, attention_mask)

        valid_len = int(attention_mask[0].sum().item())
        if drop_idx >= valid_len:
            drop_idx = 0
        features = hidden[:, drop_idx:valid_len, :]

        align_dtype = next(self.alignment_layer.parameters()).dtype
        align_device = next(self.alignment_layer.parameters()).device
        aligned = self.alignment_layer(features.to(align_dtype).to(align_device))
        mask = torch.ones(1, aligned.size(1), dtype=torch.long, device=aligned.device)

        target_device = next(self.transformer.parameters()).device
        return aligned.to(target_device).to(dtype), mask.to(target_device)

    @torch.inference_mode()
    def _text_to_image(
        self,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
        true_cfg_scale: float = 4.0,
    ) -> Image.Image:
        """Text-to-image generation with classifier-free guidance."""
        device = prompt_embeds.device
        dtype = prompt_embeds.dtype

        cfg_scale = true_cfg_scale
        do_cfg = cfg_scale > 1.0

        height = (height // 16) * 16
        width = (width // 16) * 16

        if do_cfg:
            neg_embeds, neg_mask = self._encode_negative_prompt(
                device, dtype, template=T2I_TEMPLATE, drop_idx=T2I_DROP_IDX
            )
            neg_txt_seq_lens = neg_mask.sum(dim=1).tolist()

        vae_scale_factor = self.vae_scale_factor
        latent_height = 2 * (height // (vae_scale_factor * 2))
        latent_width = 2 * (width // (vae_scale_factor * 2))

        num_channels_latents = 16
        latents = randn_tensor(
            (1, 1, num_channels_latents, latent_height, latent_width),
            device=device, dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(42),
        )
        latents = pack_latents(latents, 1, num_channels_latents, latent_height, latent_width)

        image_seq_len = latents.shape[1]
        mu = calculate_shift(image_seq_len)
        self.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
        timesteps = self.scheduler.timesteps

        img_h = latent_height // 2
        img_w = latent_width // 2
        img_shapes = [[(1, img_h, img_w)]]

        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist()

        print(f"  Denoising {height}x{width}, {num_inference_steps} steps" +
              (f", cfg={cfg_scale}" if do_cfg else ""))
        for i, t in enumerate(timesteps):
            if i % 10 == 0:
                print(f"    step {i}/{num_inference_steps}")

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
                noise_pred = noise_pred_neg + cfg_scale * (noise_pred_pos - noise_pred_neg)
            else:
                noise_pred = noise_pred_pos

            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = unpack_latents(latents, height, width, vae_scale_factor)

        print("  Decoding latents...")
        vae_device = next(self.vae.parameters()).device
        if latents.device != vae_device:
            latents = latents.to(vae_device)

        if latents.dim() == 4:
            latents = latents.unsqueeze(2)

        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            1.0 / torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents / latents_std + latents_mean

        with torch.no_grad():
            image = self.vae.decode(latents, return_dict=False)[0]
            if image.dim() == 5:
                image = image[:, :, 0]

        image = self.image_processor.postprocess(image, output_type='pil')[0]

        del latents
        torch.cuda.empty_cache()
        return image

    @torch.inference_mode()
    def _dit_forward_zero_cond_t(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list,
        txt_seq_lens: list,
        output_seq_len: int,
    ) -> torch.Tensor:
        """
        Custom DiT forward with zero_cond_t logic for image editing.

        Uses dual timesteps [t, 0] to separately modulate output image tokens
        (real timestep) and condition image tokens (zero timestep).
        """
        dit = self.transformer

        hidden_states = dit.img_in(hidden_states)

        encoder_hidden_states = dit.txt_norm(encoder_hidden_states)
        encoder_hidden_states = dit.txt_in(encoder_hidden_states)

        # Dual timestep conditioning
        timestep_doubled = torch.cat([timestep, timestep * 0], dim=0)
        timestep_doubled = timestep_doubled.to(hidden_states.dtype)
        temb_doubled = dit.time_text_embed(timestep_doubled, hidden_states)
        temb_real = temb_doubled[0:1]

        # Modulation index: output tokens -> real timestep, condition tokens -> zero timestep
        n_output = prod(img_shapes[0][0])
        n_cond = sum(prod(s) for s in img_shapes[0][1:])
        modulate_index = torch.tensor(
            [[0] * n_output + [1] * n_cond],
            device=hidden_states.device,
            dtype=torch.int,
        )

        image_rotary_emb = dit.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)

        for block in dit.transformer_blocks:
            img_mod_full = block.img_mod(temb_doubled)
            img_mod1, img_mod2 = img_mod_full.chunk(2, dim=-1)

            txt_mod_full = block.txt_mod(temb_real)
            txt_mod1, txt_mod2 = txt_mod_full.chunk(2, dim=-1)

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
            img_modulated2, img_gate2 = _modulate_with_index(img_normed2, img_mod2, modulate_index)
            hidden_states = hidden_states + img_gate2 * block.img_mlp(img_modulated2)

            txt_normed2 = block.txt_norm2(encoder_hidden_states)
            txt_modulated2, txt_gate2 = _modulate_simple(txt_normed2, txt_mod2)
            encoder_hidden_states = encoder_hidden_states + txt_gate2 * block.txt_mlp(txt_modulated2)

            if encoder_hidden_states.dtype == torch.float16:
                encoder_hidden_states = encoder_hidden_states.clamp(min=-65504, max=65504)

        hidden_states = dit.norm_out(hidden_states, temb_real)
        output = dit.proj_out(hidden_states)
        output = output[:, :output_seq_len]

        return output

    @torch.inference_mode()
    def _image_editing(
        self,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        images: List[Image.Image],
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 40,
        guidance_scale: Optional[float] = None,
        true_cfg_scale: float = 1.0,
    ) -> Image.Image:
        """Image editing with zero_cond_t dual-timestep modulation."""
        device = prompt_embeds.device
        dtype = prompt_embeds.dtype
        vae_device = next(self.vae.parameters()).device

        input_image = images[0].resize((width, height))
        image_tensor = self.image_processor.preprocess(input_image).to(device=vae_device, dtype=dtype)

        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(2)
            image_latents = self.vae.encode(image_tensor).latent_dist.sample()

            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(image_latents.device, image_latents.dtype)
            )
            latents_std = (
                torch.tensor(self.vae.config.latents_std)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(image_latents.device, image_latents.dtype)
            )
            image_latents = (image_latents - latents_mean) / latents_std
            image_latents = image_latents[:, :, 0]

        image_latents = image_latents.to(device)

        vae_scale_factor = self.vae_scale_factor
        latent_height = 2 * (height // (vae_scale_factor * 2))
        latent_width = 2 * (width // (vae_scale_factor * 2))

        num_channels_latents = 16
        image_latents_packed = pack_latents(image_latents, 1, num_channels_latents, latent_height, latent_width)

        noise_latents = randn_tensor(
            (1, 1, num_channels_latents, latent_height, latent_width),
            device=device, dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(42),
        )
        noise_latents_packed = pack_latents(noise_latents, 1, num_channels_latents, latent_height, latent_width)

        output_seq_len = noise_latents_packed.shape[1]
        mu = calculate_shift(output_seq_len)
        self.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
        timesteps = self.scheduler.timesteps

        latents = noise_latents_packed

        img_h = latent_height // 2
        img_w = latent_width // 2
        img_shapes = [[(1, img_h, img_w), (1, img_h, img_w)]]

        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist()

        print(f"  Editing {height}x{width}, {num_inference_steps} steps (zero_cond_t)")
        for i, t in enumerate(timesteps):
            if i % 10 == 0:
                print(f"    step {i}/{num_inference_steps}")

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

        latents = unpack_latents(latents, height, width, vae_scale_factor)

        if latents.device != vae_device:
            latents = latents.to(vae_device)

        print("  Decoding latents...")
        if latents.dim() == 4:
            latents = latents.unsqueeze(2)

        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            1.0 / torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents / latents_std + latents_mean

        with torch.no_grad():
            edited_image = self.vae.decode(latents, return_dict=False)[0]
            if edited_image.dim() == 5:
                edited_image = edited_image[:, :, 0]

        edited_image = self.image_processor.postprocess(edited_image, output_type='pil')[0]

        del latents, image_latents, image_latents_packed
        torch.cuda.empty_cache()

        return edited_image

    # ================================================================
    # Helpers
    # ================================================================

    def _extract_images_from_messages(self, messages: List[Dict[str, Any]]) -> List[Image.Image]:
        """Extract PIL images from message list."""
        images = []
        for msg in messages:
            content = msg.get('content', '')
            if isinstance(content, list):
                for item in content:
                    if item.get('type') == 'image':
                        img = load_image(item['image'])
                        images.append(img)
            elif isinstance(content, dict) and content.get('type') == 'image':
                img = load_image(content['image'])
                images.append(img)
        return images
