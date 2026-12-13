"""Three things to fit with a neural field. Each task knows how to make a training loss and how to score a field.

image   a photo: (x, y) -> RGB                                     scored by PSNR over every pixel
sdf     a 3-D shape: (x, y, z) -> signed distance                  scored by error near the surface and inside/outside IoU
nerf    a radiance field seen only through rendered photographs    scored by PSNR on held-out views
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ingp import scene
from ingp.render import render_image, render_rays

IMAGES = ("china", "flower")
KINDS = ("image", "sdf", "nerf")
SDF_TRUNCATION = 0.1             # signed distances are learned within this band of the surface


@dataclass(frozen=True)
class TaskConfig:
    kind: str = "image"
    name: str = "china"           # image: which photo
    views: int = 24               # nerf: training photographs
    view_size: int = 48           # nerf: their side length in pixels
    samples: int = 48             # nerf: samples per ray

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown task {self.kind!r}; choose from {KINDS}")
        if self.kind == "image" and self.name not in IMAGES:
            raise ValueError(f"unknown image {self.name!r}; choose from {IMAGES}")


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB for values in [0, 1]. +10 dB is a tenfold smaller squared error."""
    mse = float(F.mse_loss(prediction.clamp(0, 1), target))
    return float("inf") if mse == 0 else -10 * math.log10(mse)


def load_photo(name: str) -> torch.Tensor:
    """``[H, W, 3]`` in [0, 1]. The two photos ship with scikit-learn."""
    from sklearn.datasets import load_sample_image

    return torch.tensor(load_sample_image(f"{name}.jpg"), dtype=torch.float32) / 255.0


class ImageTask:
    dim_in, dim_out, metric = 2, 3, "psnr"

    def __init__(self, cfg: TaskConfig):
        self.photo = load_photo(cfg.name)
        self.height, self.width = self.photo.shape[:2]
        self.pixels = self.photo.reshape(-1, 3)
        ys, xs = torch.meshgrid(torch.arange(self.height), torch.arange(self.width), indexing="ij")
        self.coords = torch.stack([(xs + 0.5) / self.width, (ys + 0.5) / self.height], dim=-1).reshape(-1, 2)

    def loss(self, field, batch: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, len(self.pixels), (batch,), generator=generator)
        return F.mse_loss(field(self.coords[idx]), self.pixels[idx])

    @torch.no_grad()
    def predict(self, field, chunk: int = 65536) -> torch.Tensor:
        out = torch.cat([field(self.coords[i: i + chunk]) for i in range(0, len(self.coords), chunk)])
        return out.clamp(0, 1).reshape(self.height, self.width, 3)

    def evaluate(self, field) -> dict:
        return {"psnr": psnr(self.predict(field), self.photo)}


class SdfTask:
    dim_in, dim_out, metric = 3, 1, "iou"

    def __init__(self, cfg: TaskConfig, grid: int = 48):
        axis = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid
        self.grid = grid
        self.points = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
        self.truth = scene.signed_distance(self.points)

    @staticmethod
    def sample(batch: int, generator: torch.Generator) -> torch.Tensor:
        """Half uniform in the cube, half concentrated near the surface, where the detail is."""
        uniform = torch.rand(batch, 3, generator=generator)
        near = uniform[: batch // 2]
        for _ in range(3):                                                    # walk towards the surface, then jitter
            near = near.requires_grad_(True)
            d = scene.signed_distance(near)
            near = (near - d[:, None] * torch.autograd.grad(d.sum(), near)[0]).detach().clamp(0, 1)
        near = (near + 0.01 * torch.randn(near.shape, generator=generator)).clamp(0, 1)
        return torch.cat([near, uniform[batch // 2:]])

    def loss(self, field, batch: int, generator: torch.Generator) -> torch.Tensor:
        points = self.sample(batch, generator)
        target = scene.signed_distance(points).clamp(-SDF_TRUNCATION, SDF_TRUNCATION)
        return F.l1_loss(field(points).squeeze(1), target)

    @torch.no_grad()
    def predict(self, field, chunk: int = 65536) -> torch.Tensor:
        return torch.cat([field(self.points[i: i + chunk]).squeeze(1) for i in range(0, len(self.points), chunk)])

    def evaluate(self, field) -> dict:
        prediction = self.predict(field)
        inside_true, inside_pred = self.truth < 0, prediction < 0
        band = self.truth.abs() < 0.03
        return {"iou": float((inside_true & inside_pred).sum() / (inside_true | inside_pred).sum().clamp(min=1)),
                "surface_error": float((prediction[band] - self.truth[band]).abs().mean())}


def radiance_from(field):
    """Wrap a 4-output field as ``points -> (density, colour)``: exponential density, sigmoid colour."""
    def fn(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = field(points)
        return torch.exp(out[:, 0].clamp(max=10.0)), torch.sigmoid(out[:, 1:])
    return fn


class NerfTask:
    dim_in, dim_out, metric = 3, 4, "psnr"
    TEST_VIEWS = 6

    def __init__(self, cfg: TaskConfig):
        self.cfg = cfg
        self.train_cameras = scene.ring_of_cameras(cfg.views)
        self.test_cameras = scene.ring_of_cameras(self.TEST_VIEWS, elevations=(28.0,), offset=7.0)     # never seen in training
        origins, directions, colours = [], [], []
        for azimuth, elevation in self.train_cameras:
            o, d = scene.camera_rays(azimuth, elevation, cfg.view_size)
            origins.append(o)
            directions.append(d)
            colours.append(self.reference(azimuth, elevation).reshape(-1, 3))
        self.origins, self.directions, self.colours = torch.cat(origins), torch.cat(directions), torch.cat(colours)
        self.test_images = [self.reference(az, el) for az, el in self.test_cameras]

    def reference(self, azimuth: float, elevation: float) -> torch.Tensor:
        """Ground-truth photograph: the analytic scene rendered with four times the training sample count."""
        return render_image(scene.density_and_colour, azimuth, elevation, self.cfg.view_size, samples=4 * self.cfg.samples)

    def loss(self, field, batch: int, generator: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, len(self.colours), (batch,), generator=generator)
        rendered = render_rays(radiance_from(field), self.origins[idx], self.directions[idx], self.cfg.samples, generator)
        return F.mse_loss(rendered, self.colours[idx])

    @torch.no_grad()
    def predict(self, field, view: int = 0) -> torch.Tensor:
        azimuth, elevation = self.test_cameras[view]
        return render_image(radiance_from(field), azimuth, elevation, self.cfg.view_size, self.cfg.samples)

    def evaluate(self, field) -> dict:
        scores = [psnr(self.predict(field, i), image) for i, image in enumerate(self.test_images)]
        return {"psnr": sum(scores) / len(scores)}


def build_task(cfg: TaskConfig):
    return {"image": ImageTask, "sdf": SdfTask, "nerf": NerfTask}[cfg.kind](cfg)
