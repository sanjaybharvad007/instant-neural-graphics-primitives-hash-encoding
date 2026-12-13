"""Ways of presenting a coordinate in [0, 1]^d to a small MLP.

identity    the raw coordinate. An MLP on raw coordinates learns smooth functions and blurs detail.
frequency   sines and cosines at doubling frequencies (the positional encoding of the original NeRF).
hash        the multiresolution hash encoding of Mueller et al. (2022): trainable feature vectors stored
            at the vertices of several grids of increasing resolution, looked up and interpolated.

The hash encoding in one paragraph. Level l is a grid with N_l cells per axis, N_l growing geometrically
from ``base_res`` to ``max_res``. Each vertex owns ``features`` numbers in a table of at most ``2**log2_table``
rows. A coarse grid has fewer vertices than rows and gets one row per vertex. A fine grid has more vertices
than rows, so vertices are mapped to rows by a hash and some share a row (a collision); nothing resolves
collisions explicitly. A point's encoding at a level is the (bi/tri)linear interpolation of the rows of the
vertices around it, and the full encoding concatenates all levels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

ENCODINGS = ("identity", "frequency", "hash")
PRIMES = (1, 2654435761, 805459861)          # per-axis multipliers of the spatial hash in the paper


@dataclass(frozen=True)
class EncodingConfig:
    kind: str = "hash"
    levels: int = 12              # hash: number of grids
    features: int = 2             # hash: numbers stored per vertex
    log2_table: int = 15          # hash: at most 2**log2_table rows per level
    base_res: int = 8             # hash: cells per axis at the coarsest level
    max_res: int = 512            # hash: cells per axis at the finest level
    interpolate: bool = True      # hash: interpolate between vertices (False: use the nearest vertex)
    frequencies: int = 10         # frequency: number of octaves

    def __post_init__(self):
        if self.kind not in ENCODINGS:
            raise ValueError(f"unknown encoding {self.kind!r}; choose from {ENCODINGS}")
        if self.levels < 1 or self.features < 1 or self.frequencies < 1:
            raise ValueError("levels, features and frequencies must be positive")
        if not 1 <= self.log2_table <= 24:
            raise ValueError("log2_table must be between 1 and 24")
        if not 1 <= self.base_res <= self.max_res:
            raise ValueError("need 1 <= base_res <= max_res")


def level_resolutions(cfg: EncodingConfig) -> list[int]:
    """Cells per axis at each level: geometric growth from ``base_res`` to ``max_res``."""
    if cfg.levels == 1:
        return [cfg.base_res]
    growth = math.exp((math.log(cfg.max_res) - math.log(cfg.base_res)) / (cfg.levels - 1))
    return [int(math.floor(cfg.base_res * growth ** level + 1e-9)) for level in range(cfg.levels)]


class IdentityEncoding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = self.out_dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2 - 1


class FrequencyEncoding(nn.Module):
    """``[x, sin(2^k pi x), cos(2^k pi x)]`` for k = 0 .. frequencies - 1."""

    def __init__(self, dim: int, frequencies: int):
        super().__init__()
        self.dim, self.out_dim = dim, dim * (1 + 2 * frequencies)
        self.register_buffer("scales", math.pi * 2.0 ** torch.arange(frequencies, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = (x[:, :, None] * self.scales).flatten(1)
        return torch.cat([x * 2 - 1, torch.sin(angles), torch.cos(angles)], dim=1)


class HashEncoding(nn.Module):
    def __init__(self, dim: int, cfg: EncodingConfig, seed: int = 0):
        super().__init__()
        if dim not in (2, 3):
            raise ValueError("the hash encoding is implemented for 2 and 3 dimensions")
        self.dim, self.cfg = dim, cfg
        self.resolutions = level_resolutions(cfg)
        self.table_size = 2 ** cfg.log2_table
        self.out_dim = cfg.levels * cfg.features
        # a level is stored densely (one row per vertex, no collisions) when all its vertices fit in the table
        self.rows = [min((res + 1) ** dim, self.table_size) for res in self.resolutions]
        self.dense = [(res + 1) ** dim <= self.table_size for res in self.resolutions]
        generator = torch.Generator().manual_seed(seed)
        self.tables = nn.ParameterList(
            nn.Parameter((torch.rand(rows, cfg.features, generator=generator) * 2 - 1) * 1e-4) for rows in self.rows)
        corners = torch.tensor([[(c >> axis) & 1 for axis in range(dim)] for c in range(2 ** dim)], dtype=torch.long)
        self.register_buffer("corners", corners, persistent=False)                      # [2^d, d]
        self.register_buffer("primes", torch.tensor(PRIMES[:dim], dtype=torch.long), persistent=False)

    def vertex_rows(self, level: int, vertices: torch.Tensor) -> torch.Tensor:
        """Table row of each integer grid vertex ``[..., d]`` at a level."""
        if self.dense[level]:
            stride = self.resolutions[level] + 1
            index = vertices[..., 0]
            for axis in range(1, self.dim):
                index = index + vertices[..., axis] * stride ** axis
            return index
        hashed = vertices[..., 0] * self.primes[0]
        for axis in range(1, self.dim):
            hashed = hashed ^ (vertices[..., axis] * self.primes[axis])
        return hashed % self.table_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, d]`` coordinates in [0, 1] -> ``[B, levels * features]``."""
        outputs = []
        for level, res in enumerate(self.resolutions):
            position = x * res
            if not self.cfg.interpolate:
                nearest = position.round().long().clamp(0, res)
                outputs.append(self.tables[level][self.vertex_rows(level, nearest)])
                continue
            base = position.floor().clamp(0, res - 1)                                   # so that x = 1 uses the last cell
            frac = position - base
            vertices = base.long()[:, None, :] + self.corners[None, :, :]               # [B, 2^d, d]
            weights = torch.where(self.corners[None, :, :] == 1, frac[:, None, :], 1 - frac[:, None, :]).prod(dim=2)
            rows = self.tables[level][self.vertex_rows(level, vertices)]                # [B, 2^d, F]
            outputs.append((rows * weights[:, :, None]).sum(dim=1))
        return torch.cat(outputs, dim=1)

    def level_stats(self) -> list[dict]:
        """Per level: resolution, vertices, rows, and how many vertices share each row on average."""
        return [{"level": level, "resolution": res, "vertices": (res + 1) ** self.dim, "rows": rows, "dense": dense,
                 "vertices_per_row": (res + 1) ** self.dim / rows}
                for level, (res, rows, dense) in enumerate(zip(self.resolutions, self.rows, self.dense))]


def build_encoding(dim: int, cfg: EncodingConfig, seed: int = 0) -> nn.Module:
    if cfg.kind == "identity":
        return IdentityEncoding(dim)
    if cfg.kind == "frequency":
        return FrequencyEncoding(dim, cfg.frequencies)
    return HashEncoding(dim, cfg, seed)
