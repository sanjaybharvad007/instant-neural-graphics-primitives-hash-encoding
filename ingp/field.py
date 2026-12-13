"""A neural field: an encoding of the coordinate followed by a small MLP."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ingp.encoding import EncodingConfig, build_encoding


@dataclass(frozen=True)
class FieldConfig:
    hidden: int = 64
    layers: int = 2               # hidden layers
    seed: int = 0

    def __post_init__(self):
        if self.hidden < 1 or self.layers < 1:
            raise ValueError("hidden and layers must be positive")


class Field(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, encoding: EncodingConfig, cfg: FieldConfig = FieldConfig()):
        super().__init__()
        torch.manual_seed(cfg.seed)
        self.dim_in, self.dim_out = dim_in, dim_out
        self.encoding = build_encoding(dim_in, encoding, cfg.seed)
        widths = [self.encoding.out_dim] + [cfg.hidden] * cfg.layers
        layers: list[nn.Module] = []
        for a, b in zip(widths[:-1], widths[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.mlp = nn.Sequential(*layers, nn.Linear(cfg.hidden, dim_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, dim_in]`` coordinates in [0, 1] -> ``[B, dim_out]`` raw outputs."""
        return self.mlp(self.encoding(x))

    def param_counts(self) -> dict:
        encoding = sum(p.numel() for p in self.encoding.parameters())
        mlp = sum(p.numel() for p in self.mlp.parameters())
        return {"encoding": encoding, "mlp": mlp, "total": encoding + mlp}
