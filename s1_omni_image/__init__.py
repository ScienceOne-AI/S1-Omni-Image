"""S1-Omni-Image: a unified multimodal model that understands and generates images.

Quick start:

    from s1_omni_image import S1OmniImageModel

    model = S1OmniImageModel.from_pretrained("/path/to/S1-Omni-Image")
    result = model.generate(messages=[{"role": "user", "content": "a cat in a spacesuit"}])
    result["image"].save("cat.png")
"""

from ._version import __version__
from .alignment import AlignmentLayer
from .modeling import DeviceMap, GenerationDefaults, S1OmniImageModel
from .prompts import (
    DEFAULT_SYSTEM_PROMPT,
    QWEN3_CHAT_TEMPLATE,
    QWEN3_EDIT_TEMPLATE,
    QWEN3_T2I_TEMPLATE,
)

__all__ = [
    "__version__",
    "S1OmniImageModel",
    "GenerationDefaults",
    "DeviceMap",
    "AlignmentLayer",
    "DEFAULT_SYSTEM_PROMPT",
    "QWEN3_T2I_TEMPLATE",
    "QWEN3_EDIT_TEMPLATE",
    "QWEN3_CHAT_TEMPLATE",
]
