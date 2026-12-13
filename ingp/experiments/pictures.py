"""E8. Export the pictures behind the figures, the blog and the viewer as image files."""
from __future__ import annotations

from pathlib import Path

import torch

from ingp.registry import IMAGE_METHODS, METHODS_3D
from ingp.store import Store
from ingp.tasks import NerfTask, TaskConfig, load_photo

PHOTO = "china"


def _save(image: torch.Tensor, path: Path, quality: int = 85) -> None:
    """``[H, W, 3]`` uint8 or float in [0, 1] -> JPEG or PNG by extension."""
    from PIL import Image

    if image.dtype != torch.uint8:
        image = (image.clamp(0, 1) * 255).round().to(torch.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.numpy()).save(path, quality=quality) if path.suffix == ".jpg" else Image.fromarray(image.numpy()).save(path)


def pictures(store: Store, runs_dir: Path, out_dir: Path | None = None) -> None:
    """Writes ``<out_dir>/<photo>/<method>_<step>.jpg`` and ``nerf/<method>_<step>.png``; records what exists."""
    out_dir = Path(out_dir) if out_dir is not None else Path(runs_dir).parent / "results" / "pictures"
    _save(load_photo(PHOTO), out_dir / PHOTO / "truth.jpg")
    index = {"photo": PHOTO, "methods": {}, "nerf": {}}
    for method in IMAGE_METHODS:
        snapshots = torch.load(Path(runs_dir) / f"{PHOTO}-{method}-s0" / "snapshots.pt", weights_only=True)
        history = {h["step"]: h for h in store.run(f"{PHOTO}-{method}-s0")["history"]}
        for step, image in snapshots.items():
            _save(image, out_dir / PHOTO / f"{method}_{step}.jpg")
        index["methods"][method] = [{"step": s, "seconds": history[s]["seconds"], "psnr": history[s]["psnr"]} for s in sorted(snapshots)]
    task = NerfTask(TaskConfig("nerf"))
    _save(task.test_images[0], out_dir / "nerf" / "truth.png")
    for method in METHODS_3D:
        snapshots = torch.load(Path(runs_dir) / f"nerf-{method}-s0" / "snapshots.pt", weights_only=True)
        history = {h["step"]: h for h in store.run(f"nerf-{method}-s0")["history"]}
        for step, image in snapshots.items():
            _save(image, out_dir / "nerf" / f"{method}_{step}.png")
        index["nerf"][method] = [{"step": s, "seconds": history[s]["seconds"], "psnr": history[s]["psnr"]} for s in sorted(snapshots)]
    store.put("pictures", "index", index)
