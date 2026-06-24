<div align="center">

# S1-Omni-Image

**A Unified Multimodal Model for Scientific Image Understanding, Generation, and Editing**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue.svg?logo=github)](https://github.com/ScienceOne-AI/S1-Omni-Image)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow.svg)](https://huggingface.co/ScienceOne-AI/S1-Omni-Image)
[![ModelScope](https://img.shields.io/badge/ModelScope-Model-blue.svg)](https://modelscope.cn/models/ScienceOne-AI/S1-Omni-Image)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24441-b31b1b.svg)](https://arxiv.org/abs/2606.24441)

English | [简体中文](README_zh.md)

</div>

## 📖 Introduction

**S1-Omni-Image** is a unified multimodal model developed by the ScienceOne team at the Chinese Academy of Sciences for scientific scenarios. It supports **scientific image understanding, scientific image generation, and scientific image editing** within a single framework.

Built on the scientific multimodal reasoning foundation model [**S1-VL-32B**](https://modelscope.cn/models/ScienceOne-AI/S1-VL-32B), S1-Omni-Image adopts a unified **Think-Before-Generate** paradigm. Given a user instruction and optional input image, the model first produces task-oriented reasoning, a textual response, and a task-specific token. The hidden states from this reasoning process are then used to guide subsequent image generation or image editing. The model is optimized for scientific illustration generation and text rendering, and further unifies scientific image segmentation, medical image translation, and medical image super-resolution under an image-editing formulation.

S1-Omni-Image substantially improves scientific illustration generation over mainstream open-source models, achieves leading results on multiple scientific image editing benchmarks, and preserves the scientific image understanding and reasoning capability of S1-VL-32B.

<div align="center">

<img src="assets/fig-1-benchmark.png" width="100%">

</div>


## 📥 Models and Dataset

The model weights and the SciGenEdit-10K dataset are available on Hugging Face and ModelScope.

### Model Weights

| Platform | Link |
| --- | --- |
| Hugging Face | [ScienceOne-AI/S1-Omni-Image](https://huggingface.co/ScienceOne-AI/S1-Omni-Image) |
| ModelScope | [ScienceOne-AI/S1-Omni-Image](https://modelscope.cn/models/ScienceOne-AI/S1-Omni-Image) |

### SciGenEdit-10K Dataset

| Platform | Link |
| --- | --- |
| Hugging Face | [ScienceOne-AI/SciGenEdit-10K](https://huggingface.co/datasets/ScienceOne-AI/SciGenEdit-10K) |
| ModelScope | [ScienceOne-AI/SciGenEdit-10K](https://modelscope.cn/datasets/ScienceOne-AI/SciGenEdit-10K) |


## 🎨 Showcase

### Scientific Image Generation

The following examples demonstrate S1-Omni-Image's representative capabilities in scientific image generation, including multi-disciplinary, multi-format, and text-rich scientific illustration generation.

<div align="center">

<img src="assets/fig-2-intro-cases-gen.png" width="100%">

</div>

### Scientific Image Editing

The following examples demonstrate S1-Omni-Image's representative capabilities in scientific image editing, including scientific illustration editing, scientific image segmentation, medical image translation, and medical image super-resolution.

<div align="center">

<img src="assets/fig-3-intro-cases-edit.png" width="100%">

</div>


## 🚀 Usage

### Installation

```bash
git clone https://github.com/ScienceOne-AI/S1-Omni-Image.git
cd S1-Omni-Image
pip install -e ".[server]"

# Strongly recommended on Ampere and newer GPUs
pip install flash-attn --no-build-isolation
```

The editable installation registers one command on your `$PATH`:

| Command | Purpose |
| --- | --- |
| `s1-omni-image-serve` | Start the OpenAI-compatible API server. |

You can also run `python -m s1_omni_image.server ...`, which is equivalent.

---

### Model Weights

Download the exported **S1-Omni-Image/** directory from the release channel. It should contain at least the following files:

```text
S1-Omni-Image/
├── config.json                         # component configs + key-prefix definitions
├── model.safetensors.index.json        # weight_map across all shards
├── model-00001-of-NNNNN.safetensors    # weight shards (~8 GB each)
├── ...
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja
└── ...
```

Place the whole directory anywhere on disk. No further conversion is needed.

---

### Serving

```bash
s1-omni-image-serve \
    --model /path/to/S1-Omni-Image \
    --host 0.0.0.0 \
    --port 8000
```

Once the service is running, open <http://localhost:8000/> for the chat UI, or call the API directly:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
          "model": "s1-omni-image",
          "messages": [{"role": "user", "content": "Create a science education poster that visually compares the physical properties and differences among solid, liquid, and gas states of matter."}],
          "height": 1024,
          "width": 1024,
          "num_inference_steps": 50
        }'
```

Responses follow the OpenAI Chat Completion format. When the model generates an image, `choices[0].message.content` is a list of parts:

```json
[
  {"type": "text",  "text": "<think>\n...reasoning...\n</think>\n\nFinal answer and special token ..."},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]
```

The `text` field contains the model response, including the `<think>...</think>` reasoning trace and the final answer. The routing special tokens (`<image_gen>` / `<image_edit>`) are skipped during decoding via `skip_special_tokens`; they are used internally for routing and will not appear in the returned text.

#### CLI Options

| Option | Default | Description |
| --- | --- | --- |
| `--model` | _required_ | Path to the unified model directory. |
| `--host` | `0.0.0.0` | Bind address. |
| `--port` | `8000` | Bind port. |
| `--gpus` | _unset_ | Comma-separated GPU ids, e.g., `0,1`; equivalent to setting `CUDA_VISIBLE_DEVICES`. |
| `--dtype` | `bfloat16` | Floating-point dtype: `bfloat16` / `float16` / `float32`. |
| `--device` | `cuda` | Default device for components not specified in `device_map`. |
| `--log-level` | `info` | uvicorn log level. |

> **Multi-GPU deployment.** If `CUDA_VISIBLE_DEVICES` exposes two or more GPUs, the loader places Qwen3-VL on `cuda:0`, and the alignment layer, DiT, and VAE on `cuda:1`. For a custom placement strategy, call `S1OmniImageModel.from_pretrained(..., device_map={...})` from Python.

---

### Python Usage

```python
import torch
from PIL import Image
from s1_omni_image import S1OmniImageModel

model = S1OmniImageModel.from_pretrained(
    "/path/to/S1-Omni-Image",
    torch_dtype=torch.bfloat16,
)

# Text-to-image
result = model.generate(
    messages=[{"role": "user", "content": "Create a science education poster that visually compares the physical properties and differences among solid, liquid, and gas states of matter."}],
    height=1024, width=1024, num_inference_steps=50, true_cfg_scale=4.0,
)
result["image"].save("science_poster.png")

# Image editing (multimodal user message)
src = Image.open("input.jpg").convert("RGB")
result = model.generate(
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "image": src},
            {"type": "text", "text": "Change the orange modules at the bottom of the model diagram to purple."},
        ],
    }],
)
result["image"].save("edited.png")
```

Equivalent command-line scripts are available under `examples/`.

---

### API Reference

#### `POST /v1/chat/completions`

OpenAI-compatible. `content` can be either a `str` or a `List[ContentPart]` supporting `text` / `image_url`; `image_url` supports `data:` URLs.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `string` | `s1-omni-image` | Echoed back only. |
| `messages` | `array` | - | OpenAI message list. |
| `temperature` | `float` | `0.7` | Sampling temperature. |
| `top_p` | `float` | `0.9` | Nucleus sampling. |
| `max_tokens` | `int` | `2048` | Maximum new tokens for the LM step. |
| `height` / `width` | `int` | `1024` | Output resolution, floored to a multiple of 16. |
| `num_inference_steps` | `int` | `50` | Number of diffusion steps. |
| `true_cfg_scale` | `float` | `4.0` | Text-to-image CFG scale. |
| `seed` | `int` | `42` | Noise seed. |

#### `GET /v1/models`

Returns the single model entry `s1-omni-image`.

#### `GET /health`

Returns `200` once the model is loaded, and `503` while it is loading.

---

### Project Layout

```text
S1-Omni-Image/
├── pyproject.toml          # PEP 621 metadata, CLI entry point
├── requirements.txt
├── README.md               # English
├── README_zh.md            # Chinese
├── LICENSE                 # Apache-2.0
├── s1_omni_image/          # Python package
│   ├── __init__.py         # public API
│   ├── _compat.py          # runtime compatibility patches (SDPA enable_gqa, etc.)
│   ├── prompts.py          # system prompt + chat templates
│   ├── alignment.py        # AlignmentLayer (linear / mlp / mlp_ln)
│   ├── modeling.py         # S1OmniImageModel + zero_cond_t
│   ├── loading.py          # sharded safetensors loading and meta_init helpers
│   ├── utils.py            # latent pack/unpack, image resize, drop_idx
│   └── server/
│       ├── app.py          # FastAPI factory
│       ├── schemas.py      # Pydantic request/response schemas
│       ├── conversion.py   # OpenAI ↔ internal message conversion
│       ├── __main__.py     # `s1-omni-image-serve` CLI
│       └── static/index.html
└── examples/
    ├── chat_completions.py
    ├── text_to_image.py
    └── image_editing.py
```

---

### Inference Pipeline

The Qwen3-VL backbone first reads the user instruction and outputs the full reasoning trace. The model then automatically decides the next step according to the special token it generates: `<image_gen>` triggers **text-to-image generation**, `<image_edit>` triggers **image editing**, and if neither appears, the model returns only a **text response** without running the diffusion module. The whole decision process is completed end-to-end within the unified model, with no external router. The server-side `mode` field can also force `t2i` / `edit` / `chat`.


## ⚠️ Limitations

Although S1-Omni-Image is specifically optimized for scientific image generation and editing, the current version still has several limitations:

- **Complex text rendering**: Long text, dense annotations, and complex Chinese text may still contain misspellings, wrong characters, or blurred glyphs.
- **Fine-grained local editing**: Complex instructions, multi-object editing, and strongly constrained local modifications may still be insufficiently executed or spatially misaligned.
- **General image aesthetics**: The model focuses on scientific image tasks and may not outperform frontier general-purpose models on open-domain natural image generation or creative design.
- **Professional reliability**: In high-stakes medical or scientific scenarios, model outputs should be reviewed by domain experts and should not be directly used for diagnosis, experiments, or decision-making.

## 📄 License

This project is released under the Apache License 2.0. Please also comply with the licenses of the underlying foundation models, datasets, and third-party components.

## 📚 Citation

If you find S1-Omni-Image useful for your research or applications, please cite our work:

```bibtex
@article{li2026s1omniimage,
  title={S1-Omni-Image: A Unified Model for Scientific Image Understanding, Generation, and Editing},
  author={Li, Qingxiao and Wang, Zikai and Wang, Qingli and Xu, Nan},
  journal={arXiv preprint arXiv:2606.24441},
  year={2026}
}
```
