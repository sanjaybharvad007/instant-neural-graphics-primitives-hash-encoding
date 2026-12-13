"""E7. The C inference kernel: does it compute the same image as PyTorch, and how fast?"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import torch

from ingp.export import build_kernel, compiler, export_field, run_kernel, torch_render
from ingp.store import Store
from ingp.train import load

MODEL = "china-hash-s0"


def _torch_throughput(field, width: int, height: int, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        torch_render(field, width, height)
        best = min(best, time.perf_counter() - started)
    return width * height / best / 1e6


def kernel(store: Store, runs_dir: Path, scales=(1, 2), repeats: int = 3) -> None:
    if compiler() is None:
        store.put("kernel", "result", {"available": False})
        return
    field, result = load(Path(runs_dir) / MODEL)
    height, width = 427, 640
    with tempfile.TemporaryDirectory() as tmp:
        binary, textbook = build_kernel(tmp), build_kernel(tmp, textbook_mlp=True)
        model = Path(tmp) / "model.bin"
        size = export_field(field, model)
        image, _ = run_kernel(binary, model, width, height)
        difference = (image.int() - torch_render(field, width, height).int()).abs()
        cores = os.cpu_count() or 1
        rows = []
        for scale in scales:
            w, h = width * scale, height * scale
            row = {"width": w, "height": h, "torch_1_thread": _torch_throughput(field, w, h, repeats),
                   "c_textbook_1_thread": run_kernel(textbook, model, w, h, threads=1, repeats=repeats)[1]["mpix_per_s"]}
            for threads in sorted({1, cores}):
                row[f"c_{threads}_thread"] = run_kernel(binary, model, w, h, threads=threads, repeats=repeats)[1]["mpix_per_s"]
            rows.append(row)
    store.put("kernel", "result", {
        "available": True, "model": MODEL, "model_bytes": size, "cores": cores, "torch_threads": torch.get_num_threads(),
        "max_level_difference": int(difference.max()), "pixels_differing": float((difference > 0).float().mean()),
        "throughput": rows})
