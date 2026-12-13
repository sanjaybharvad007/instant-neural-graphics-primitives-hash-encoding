"""Volume rendering: turn a density-and-colour field into pixel colours along camera rays.

For samples at distances t_1 < ... < t_n along a ray with spacing delta,

    alpha_i = 1 - exp(-density_i * delta)                    how much of the light sample i stops
    T_i     = prod_{j < i} (1 - alpha_j)                     how much reaches sample i
    pixel   = sum_i T_i * alpha_i * colour_i + T_end * background

which is the quadrature used by NeRF (Mildenhall et al., 2020).
"""
from __future__ import annotations

from typing import Callable

import torch

BACKGROUND = 1.0                 # white
FieldFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def ray_box(origins: torch.Tensor, directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Entry and exit distances of each ray through the unit cube (exit <= entry when it misses)."""
    inv = 1.0 / torch.where(directions.abs() < 1e-9, torch.full_like(directions, 1e-9), directions)
    a, b = (0.0 - origins) * inv, (1.0 - origins) * inv
    near = torch.minimum(a, b).max(dim=1).values.clamp(min=0)
    far = torch.maximum(a, b).min(dim=1).values
    return near, far


def render_rays(field: FieldFn, origins: torch.Tensor, directions: torch.Tensor, samples: int = 48,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Pixel colours ``[R, 3]``. With a generator, sample positions are jittered within their intervals (for training)."""
    near, far = ray_box(origins, directions)
    hit = far > near
    span = (far - near).clamp(min=0)
    offsets = (torch.arange(samples, dtype=torch.float32)[None, :] +
               (torch.rand(len(origins), samples, generator=generator) if generator is not None else 0.5)) / samples
    t = near[:, None] + offsets * span[:, None]                                         # [R, S]
    points = (origins[:, None, :] + t[..., None] * directions[:, None, :]).clamp(0, 1)
    density, colour = field(points.reshape(-1, 3))
    density, colour = density.reshape(len(origins), samples), colour.reshape(len(origins), samples, 3)
    alpha = 1 - torch.exp(-density * (span / samples)[:, None])
    transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], dim=1), dim=1)
    weights = transmittance * alpha * hit[:, None]
    return (weights[..., None] * colour).sum(dim=1) + (1 - weights.sum(dim=1, keepdim=True)) * BACKGROUND


@torch.no_grad()
def render_image(field: FieldFn, azimuth: float, elevation: float, size: int, samples: int = 48, chunk: int = 8192) -> torch.Tensor:
    """A full ``[size, size, 3]`` image from one camera."""
    from ingp.scene import camera_rays

    origins, directions = camera_rays(azimuth, elevation, size)
    parts = [render_rays(field, origins[i: i + chunk], directions[i: i + chunk], samples) for i in range(0, len(origins), chunk)]
    return torch.cat(parts).reshape(size, size, 3).clamp(0, 1)
