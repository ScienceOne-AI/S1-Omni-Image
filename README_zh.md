<div align="center">

# S1-Omni-Image

**面向科学图像理解、生成与编辑的统一多模态模型**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue.svg?logo=github)](https://github.com/ScienceOne-AI/S1-Omni-Image)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow.svg)](https://huggingface.co/ScienceOne-AI/S1-Omni-Image)
[![ModelScope](https://img.shields.io/badge/ModelScope-Model-blue.svg)](https://modelscope.cn/models/ScienceOne-AI/S1-Omni-Image)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24441-b31b1b.svg)](https://arxiv.org/abs/2606.24441)

[English](README.md) | 简体中文

</div>

## 📖 简介

**S1-Omni-Image** 是中国科学院 “磐石·科学基础大模型”（ScienceOne）团队研发的面向科学场景的统一多模态模型，支持 **科学图像理解、科学图像生成与科学图像编辑**。

模型基于科学多模态推理基座 [**S1-VL-32B**](https://modelscope.cn/models/ScienceOne-AI/S1-VL-32B)，采用统一的 **Think-Before-Generate** 范式：先根据用户指令和输入图像生成面向任务的推理过程、文本回答和任务专用 token，再利用推理过程的隐状态指导后续的图像生成与编辑。模型针对科研插图生成及文字渲染需求进行了系统优化，并将科学图像分割、医学图像翻译、医学图像超分辨率等任务统一到科学图像编辑任务范式。

S1-Omni-Image 在科研插图生成任务上显著优于主流开源模型，在多个科学图像编辑基准上达到领先水平，同时较好保持了 S1-VL-32B 的科学图像理解与推理能力。

<div align="center">

<img src="assets/fig-1-benchmark.png" width="100%">

</div>


## 📥 模型与数据集下载

模型权重和 SciGenEdit-10K 数据集已发布至 Hugging Face 和 ModelScope，欢迎下载和使用。

### 模型权重

| 平台 | 地址 |
| --- | --- |
| Hugging Face | [ScienceOne-AI/S1-Omni-Image](https://huggingface.co/ScienceOne-AI/S1-Omni-Image) |
| ModelScope | [ScienceOne-AI/S1-Omni-Image](https://modelscope.cn/models/ScienceOne-AI/S1-Omni-Image) |

### SciGenEdit-10K 数据集

| 平台 | 地址 |
| --- | --- |
| Hugging Face | [ScienceOne-AI/SciGenEdit-10K](https://huggingface.co/datasets/ScienceOne-AI/SciGenEdit-10K) |
| ModelScope | [ScienceOne-AI/SciGenEdit-10K](https://modelscope.cn/datasets/ScienceOne-AI/SciGenEdit-10K) |


## 🎨 案例展示

### 科学图像生成

下图展示了 S1-Omni-Image 在科学图像生成任务中的代表性能力，包括多学科、多类型、复杂文本的科研插图生成案例。

<div align="center">

<img src="assets/fig-2-intro-cases-gen.png" width="100%">

</div>

### 科学图像编辑

下图展示了 S1-Omni-Image 在科学图像编辑任务中的代表性能力，包括科学插图编辑、科学图像分割、医学图像翻译和医学图像超分辨率等任务案例。

<div align="center">

<img src="assets/fig-3-intro-cases-edit.png" width="100%">

</div>


## 🚀 使用说明

### 安装

```bash
git clone https://github.com/ScienceOne-AI/S1-Omni-Image.git
cd S1-Omni-Image
pip install -e ".[server]"

# Ampere 及以上 GPU 强烈建议安装 flash-attn
pip install flash-attn --no-build-isolation
```

`-e` 安装会向 `$PATH` 注册一个命令：

| 命令 | 作用 |
| --- | --- |
| `s1-omni-image-serve` | 启动 OpenAI 兼容 API 服务。 |

也可以直接用 `python -m s1_omni_image.server ...`，等价。

---

### 模型权重

请从发布渠道下载已经导出好的 **S1-Omni-Image/** 目录，里面应该至少包含以下文件：

```text
S1-Omni-Image/
├── config.json                         # 各组件配置 + key 前缀定义
├── model.safetensors.index.json        # 所有分片的 weight_map
├── model-00001-of-NNNNN.safetensors    # 权重分片（每片 ~8 GB）
├── ...
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja
└── ...
```

把整个目录放到本地任意路径即可，不需要再做任何转换。

---

### 启动服务

```bash
s1-omni-image-serve \
    --model /path/to/S1-Omni-Image \
    --host 0.0.0.0 \
    --port 8000
```

启动后浏览器访问 <http://localhost:8000/> 就能看到聊天 UI；也可以直接调用 API：

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
          "model": "s1-omni-image",
          "messages": [{"role": "user", "content": "绘制一张科普教育海报，直观对比固态、液态与气态三种物质形态的物理特征及相互区别。"}],
          "height": 1024,
          "width": 1024,
          "num_inference_steps": 50
        }'
```

返回结果遵循 OpenAI Chat Completion 格式。当模型生成图像时，`choices[0].message.content` 会是一个 parts 列表：

```json
[
  {"type": "text",  "text": "<think>\n...思考过程...\n</think>\n\n最终回答及 special token ..."},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]
```

其中 `text` 是模型的回复，即 `<think>...</think>` 思考过程加上最终回答。路由用的特殊 token（`<image_gen>` / `<image_edit>`）在解码时被 `skip_special_tokens` 跳过，只在内部用于路由判断，不会出现在返回文本里。

#### 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model` | _必填_ | 统一模型目录路径。 |
| `--host` | `0.0.0.0` | 监听地址。 |
| `--port` | `8000` | 监听端口。 |
| `--gpus` | _未设_ | 逗号分隔的 GPU id，例如 `0,1`，等价于设置 `CUDA_VISIBLE_DEVICES`。 |
| `--dtype` | `bfloat16` | 浮点 dtype：`bfloat16` / `float16` / `float32`。 |
| `--device` | `cuda` | 默认设备（未在 `device_map` 中指定的组件会落到这里）。 |
| `--log-level` | `info` | uvicorn 日志级别。 |

> **多卡部署。** 如果 `CUDA_VISIBLE_DEVICES` 暴露 ≥ 2 张 GPU，加载器会自动把 Qwen3-VL 放在 `cuda:0`，对齐层、DiT、VAE 放在 `cuda:1`。需要自定义放置策略时，可以在 Python 侧调用 `S1OmniImageModel.from_pretrained(..., device_map={...})`。

---

### 在 Python 中调用

```python
import torch
from PIL import Image
from s1_omni_image import S1OmniImageModel

model = S1OmniImageModel.from_pretrained(
    "/path/to/S1-Omni-Image",
    torch_dtype=torch.bfloat16,
)

# 文生图
result = model.generate(
    messages=[{"role": "user", "content": "绘制一张科普教育海报，直观对比固态、液态与气态三种物质形态的物理特征及相互区别。"}],
    height=1024, width=1024, num_inference_steps=50, true_cfg_scale=4.0,
)
result["image"].save("fox.png")

# 图像编辑（多模态 user 消息）
src = Image.open("input.jpg").convert("RGB")
result = model.generate(
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "image": src},
            {"type": "text", "text": "把模型示意图下方橙色模块换成紫色"},
        ],
    }],
)
result["image"].save("edited.png")
```

`examples/` 目录下提供了等价的命令行脚本。

---

### API 参考

#### `POST /v1/chat/completions`

OpenAI 兼容。`content` 既可以是 `str`，也可以是 `List[ContentPart]`（支持 `text` / `image_url`，`image_url` 支持 `data:` URL）。

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `model` | `string` | `s1-omni-image` | 仅作回显。 |
| `messages` | `array` | - | OpenAI 消息列表。 |
| `temperature` | `float` | `0.7` | 采样温度。 |
| `top_p` | `float` | `0.9` | 核采样。 |
| `max_tokens` | `int` | `2048` | LM 步骤的最大新 token。 |
| `height` / `width` | `int` | `1024` | 输出分辨率，会向下取 16 的整数倍。 |
| `num_inference_steps` | `int` | `50` | 扩散步数。 |
| `true_cfg_scale` | `float` | `4.0` | 文生图 CFG scale。 |
| `seed` | `int` | `42` | 噪声种子。 |

#### `GET /v1/models`

返回唯一的模型条目 `s1-omni-image`。

#### `GET /health`

模型加载完毕返回 `200`，加载中返回 `503`。

---

### 项目结构

```text
S1-Omni-Image/
├── pyproject.toml          # PEP 621 元数据，CLI 入口
├── requirements.txt
├── README.md               # English
├── README_zh.md            # 中文（本文件）
├── LICENSE                 # Apache-2.0
├── s1_omni_image/          # Python 包
│   ├── __init__.py         # 公开 API
│   ├── _compat.py          # 运行时兼容补丁（SDPA enable_gqa 等）
│   ├── prompts.py          # system prompt + 聊天模板
│   ├── alignment.py        # AlignmentLayer (linear / mlp / mlp_ln)
│   ├── modeling.py         # S1OmniImageModel + zero_cond_t
│   ├── loading.py          # 分片 safetensors 加载、meta_init 工具
│   ├── utils.py            # latent pack/unpack、图像 resize、drop_idx
│   └── server/
│       ├── app.py          # FastAPI 工厂
│       ├── schemas.py      # Pydantic 请求/响应
│       ├── conversion.py   # OpenAI ↔ 内部消息互转
│       ├── __main__.py     # `s1-omni-image-serve` CLI
│       └── static/index.html
└── examples/
    ├── chat_completions.py
    ├── text_to_image.py
    └── image_editing.py
```

---

### 推理流程

Qwen3-VL 主干先读取用户指令并输出完整的思考过程，然后根据它生成的特殊 token 自动决定下一步：出现 `<image_gen>` 则进行 **文生图**，出现 `<image_edit>` 则进行 **图像编辑**，两者都没有则只返回 **文字回答**（不经过扩散模型）。整个判断在统一模型内端到端完成，无需外部路由。（服务端的 `mode` 字段也可强制指定 `t2i` / `edit` / `chat`。）


## ⚠️ 局限性

尽管 S1-Omni-Image 在科学图像生成与编辑任务上进行了针对性优化，当前版本仍存在以下局限：

- **复杂文字渲染**：在长文本、密集和复杂中文场景中，仍可能出现错别字或文字模糊。
- **精细局部编辑**：复杂指令、多目标编辑和强约束局部修改仍可能出现执行不充分或区域偏移。
- **通用图像美学**：模型重点优化科学图像任务，在开放域自然图像或创意设计任务上不一定优于通用旗舰模型。
- **专业可靠性**：医学、科研等高风险场景中，模型输出应由专业人员复核，不应直接作为诊断、实验或决策依据。

## 📄 许可协议

本项目基于 Apache License 2.0 发布。模型使用时请同时遵守所依赖基础模型、数据和第三方组件的相关协议。

## 📚 引用

如果您在研究或应用中使用了 S1-Omni-Image，欢迎引用我们的工作：

```bibtex
@article{li2026s1omniimage,
  title={S1-Omni-Image: A Unified Model for Scientific Image Understanding, Generation, and Editing},
  author={Li, Qingxiao and Wang, Zikai and Wang, Qingli and Xu, Nan},
  journal={arXiv preprint arXiv:2606.24441},
  year={2026}
}
```
