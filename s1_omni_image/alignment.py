"""Alignment layer that maps Qwen3-VL hidden states to the DiT condition space.

Three architectures are supported, controlled by ``layer_type``:

* ``linear``  – plain ``nn.Linear``
* ``mlp``     – ``Linear → GELU → Linear`` (default)
* ``mlp_ln``  – ``Linear → LayerNorm → GELU → Linear → LayerNorm``

The state-dict keys differ between variants; the exporter records the variant
used for a given checkpoint inside ``config.json["alignment_mlp"]["type"]``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AlignmentLayer(nn.Module):
    """Project Qwen3-VL hidden states (``input_dim``) to DiT space (``output_dim``)."""

    def __init__(
        self,
        input_dim: int = 5120,
        output_dim: int = 3584,
        hidden_dim: int | None = None,
        layer_type: str = "mlp",
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        if layer_type == "mlp_ln":
            if hidden_dim is None:
                raise ValueError("hidden_dim is required when layer_type='mlp_ln'")
            self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
            self.ln1 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, output_dim, bias=True)
            self.ln2 = nn.LayerNorm(output_dim)
            self.act = nn.GELU()
        elif layer_type == "mlp":
            if hidden_dim is None:
                raise ValueError("hidden_dim is required when layer_type='mlp'")
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim, bias=True),
                nn.GELU(),
                nn.Linear(hidden_dim, output_dim, bias=True),
            )
        elif layer_type == "linear":
            self.projection = nn.Linear(input_dim, output_dim, bias=True)
        else:
            raise ValueError(
                f"Unknown alignment layer_type={layer_type!r}; "
                "expected one of 'linear', 'mlp', 'mlp_ln'"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer_type == "mlp_ln":
            x = self.fc1(x)
            x = self.ln1(x)
            x = self.act(x)
            x = self.fc2(x)
            x = self.ln2(x)
            return x
        if self.layer_type == "mlp":
            return self.net(x)
        return self.projection(x)


__all__ = ["AlignmentLayer"]
