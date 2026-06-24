"""Chat templates and special tokens used by S1-Omni-Image.

The system prompt is wired into every template. The ``{}`` placeholder is the
user prompt. Keep these strings in sync with the format used during training,
otherwise the conditioning slice handed to the DiT will be wrong.
"""

from __future__ import annotations

DEFAULT_SYSTEM_PROMPT = (
    "你是中国科学院磐石团队训练的 S1-Omni 统一架构多模态模型，"
    "具备多模态图像理解和生成能力。"
)

QWEN3_T2I_TEMPLATE = (
    "<|im_start|>system\n" + DEFAULT_SYSTEM_PROMPT
    + "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

QWEN3_EDIT_TEMPLATE = (
    "<|im_start|>system\n" + DEFAULT_SYSTEM_PROMPT
    + "<|im_end|>\n<|im_start|>user\n"
    "<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

QWEN3_CHAT_TEMPLATE = QWEN3_T2I_TEMPLATE

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "QWEN3_T2I_TEMPLATE",
    "QWEN3_EDIT_TEMPLATE",
    "QWEN3_CHAT_TEMPLATE",
]
