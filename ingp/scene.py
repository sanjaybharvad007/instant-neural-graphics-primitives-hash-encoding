"""An analytic 3-D scene and cameras: the ground truth for the signed-distance and radiance-field tasks.

Everything lives in the unit cube [0, 1]^3. The scene is three solid shapes: a torus, a sphere and a
rounded box. ``signed_distance`` is exact outside the shapes and a lower bound where they overlap.
"""
from __future__ import annotations

import math

import torch

# name, colour
SHAPES = (("torus", (0.95, 0.45, 0.15)), ("sphere", (0.15, 0.50, 0.90)), ("box", (0.20, 0.75, 0.55)))
DENSITY_SCALE = 60.0             # how opaque the inside of a shape is
SOFTNESS = 0.012                 # width of the transition from empty to solid


def shape_distances(p: torch.Tensor) -> torch.Tensor:
    """``[N, 3]`` points -> ``[N, 3]`` signed distance to each shape (negative inside)."""
    q = p - torch.tensor([0.5, 0.5, 0.42])
    ring = torch.stack([torch.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - 0.26, q[:, 2]], dim=1)
    torus = ring.norm(dim=1) - 0.07
    sphere = (p - torch.tensor([0.5, 0.5, 0.60])).norm(dim=1) - 0.13
    b = (p - torch.tensor([0.5, 0.5, 0.22])).abs() - torch.tensor([0.20, 0.20, 0.035])
    box = b.clamp(min=0).norm(dim=1) + b.max(dim=1).values.clamp(max=0) - 0.02
    return torch.stack([torus, sphere, box], dim=1)


def signed_distance(p: torch.Tensor) -> torch.Tensor:
    """Signed distance to the union of the shapes."""
    return shape_distances(p).min(dim=1).values


def density_and_colour(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Volume density ``[N]`` and colour ``[N, 3]``: the radiance field a renderer integrates."""
    d = shape_distances(p)
    per_shape = DENSITY_SCALE * torch.sigmoid(-d / SOFTNESS)
    density = per_shape.sum(dim=1)
    colours = torch.tensor([c for _, c in SHAPES])
    colour = (per_shape[:, :, None] * colours[None]).sum(dim=1) / density.clamp(min=1e-8)[:, None]
    return density, colour


def camera_rays(azimuth: float, elevation: float, size: int, distance: float = 1.25, fov: float = 40.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Ray origins and unit directions ``[size * size, 3]`` for a pinhole camera looking at the cube's centre."""
    centre = torch.tensor([0.5, 0.5, 0.5])
    az, el = math.radians(azimuth), math.radians(elevation)
    eye = centre + distance * torch.tensor([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    forward = torch.nn.functional.normalize(centre - eye, dim=0)
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, torch.tensor([0.0, 0.0, 1.0])), dim=0)
    up = torch.linalg.cross(right, forward)
    half = math.tan(math.radians(fov) / 2)
    pixel = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2 - 1
    v, u = torch.meshgrid(-pixel, pixel, indexing="ij")                       # image rows go top to bottom
    directions = forward[None, None] + half * (u[..., None] * right + v[..., None] * up)
    directions = torch.nn.functional.normalize(directions, dim=-1).reshape(-1, 3)
    return eye.expand_as(directions).contiguous(), directions


def ring_of_cameras(n: int, elevations: tuple[float, ...] = (15.0, 40.0), offset: float = 0.0) -> list[tuple[float, float]]:
    """``n`` (azimuth, elevation) pairs spread evenly around the scene, alternating between the elevations."""
    return [(offset + 360.0 * i / n, elevations[i % len(elevations)]) for i in range(n)]
