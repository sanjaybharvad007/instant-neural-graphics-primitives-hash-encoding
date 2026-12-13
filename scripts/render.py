"""Render the shipped photo model at any resolution, with PyTorch or with the C kernel.

    python scripts/render.py --width 1920 --out china_1920.png
    python scripts/render.py --width 1920 --engine c --threads 2

The model is a function of continuous coordinates, so it can be sampled at resolutions it never saw.
Uses the weights under results/models/, so nothing is trained. The C engine needs gcc.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ingp.export import build_kernel, export_field, run_kernel, torch_render  # noqa: E402
from ingp.train import load  # noqa: E402

MODEL = ROOT / "results" / "models" / "china-hash"
ASPECT = 427 / 640


def render(width: int, engine: str = "torch", threads: int = 1) -> tuple[torch.Tensor, float]:
    """The image ``[H, W, 3]`` uint8 and the seconds it took to compute."""
    torch.set_num_threads(1)
    field, _ = load(MODEL)
    height = max(1, round(width * ASPECT))
    if engine == "torch":
        started = time.perf_counter()
        image = torch_render(field, width, height)
        return image, time.perf_counter() - started
    with tempfile.TemporaryDirectory() as tmp:
        binary = build_kernel(tmp)
        export_field(field, Path(tmp) / "model.bin")
        image, stats = run_kernel(binary, Path(tmp) / "model.bin", width, height, threads=threads)
    return image, stats["seconds"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--engine", choices=["torch", "c"], default="torch")
    parser.add_argument("--threads", type=int, default=1, help="threads for the C engine")
    parser.add_argument("--out", default="render.png")
    args = parser.parse_args(argv)
    image, seconds = render(args.width, args.engine, args.threads)
    from PIL import Image

    Image.fromarray(image.numpy()).save(args.out)
    h, w = image.shape[:2]
    print(f"{w}x{h} rendered with {args.engine} in {seconds:.2f} s ({w * h / seconds / 1e6:.2f} megapixels per second) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
