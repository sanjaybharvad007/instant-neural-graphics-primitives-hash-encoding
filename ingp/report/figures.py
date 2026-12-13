"""Figures. Charts read measurements from the store; picture strips read the exported image files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ingp.registry import IMAGE_METHODS, METHODS_3D
from ingp.report.style import BLUE, INK, METHOD_COLOUR, METHOD_LABEL, MUTED, ORANGE, REFERENCE, band, plt, save
from ingp.store import Store
from ingp.tasks import IMAGES

CROP = (150, 250, 200, 200)            # top, left, height, width: the detail shown in close-ups


def _show(ax, image: np.ndarray, title: str = "", crop: bool = False) -> None:
    if crop:
        top, left, h, w = CROP
        image = image[top: top + h, left: left + w]
    ax.imshow(image, interpolation="nearest")
    ax.set_title(title, fontsize=9, fontweight="normal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def reconstructions(store: Store, pictures: Path, out: Path) -> str:
    index = store.get("pictures", "index")
    photo = index["photo"]
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), gridspec_kw={"height_ratios": [427 / 640, 1]})
    truth = _load(pictures / photo / "truth.jpg")
    _show(axes[0, 0], truth, "Photo")
    _show(axes[1, 0], truth, crop=True)
    axes[1, 0].set_ylabel("close-up", color=INK)
    for column, method in enumerate(IMAGE_METHODS, start=1):
        last = index["methods"][method][-1]
        image = _load(pictures / photo / f"{method}_{last['step']}.jpg")
        _show(axes[0, column], image, f"{METHOD_LABEL[method]}\n{last['psnr']:.1f} dB after {last['seconds']:.0f} s")
        _show(axes[1, column], image, crop=True)
    fig.suptitle("One photo, four ways of telling an MLP where a pixel is", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig1_reconstructions.png")


def training_curves(store: Store, pictures: Path, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, photo in zip(axes, IMAGES):
        data = store.get("encodings", photo)
        for method in IMAGE_METHODS:
            c = data[method]["curve"]
            band(ax, c["seconds"], c["psnr"], METHOD_COLOUR[method], METHOD_LABEL[method])
        ax.set(xscale="log", xlabel="training time, seconds (one CPU thread)", title=f"'{photo}' photo")
    axes[0].set_ylabel("PSNR, dB (higher is better)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Quality against training time", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig2_training_curves.png")


def table_size(store: Store, pictures: Path, out: Path) -> str:
    rows = sorted(store.experiment("table_size").values(), key=lambda r: r["log2_table"])
    xs = [r["log2_table"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7))
    band(axes[0], xs, [r["psnr"] for r in rows], BLUE, "hash encoding")
    for r in rows:
        axes[0].annotate(f"{r['params']['total'] / 1000:.0f}k", (r["log2_table"], r["psnr"]["mean"]), xytext=(0, 7),
                         textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    axes[0].set(xlabel="rows per level (log2); labels are total parameters", ylabel="PSNR, dB", title="Quality against table size")
    axes[1].bar(xs, [r["finest_vertices_per_row"] for r in rows], 0.6, color=BLUE)
    for r in rows:
        axes[1].annotate(f"{r['finest_vertices_per_row']:.0f}", (r["log2_table"], r["finest_vertices_per_row"]), xytext=(0, 3),
                         textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    axes[1].set(yscale="log", xlabel="rows per level (log2)", ylabel="grid vertices sharing one row",
                title="Collisions at the finest level (512 cells per axis)")
    axes[1].grid(axis="x", visible=False)
    for ax in axes:
        ax.set_xticks(xs)
    fig.tight_layout()
    return save(fig, out, "fig3_table_size.png")


def levels(store: Store, pictures: Path, out: Path) -> str:
    rows = sorted(store.experiment("levels").values(), key=lambda r: r["levels"])
    xs = [r["levels"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7))
    band(axes[0], xs, [r["psnr"] for r in rows], BLUE, "hash encoding")
    axes[0].set(xlabel="number of resolution levels between 8 and 512 cells per axis", ylabel="PSNR, dB", title="Quality against number of levels")
    band(axes[1], xs, [r["seconds"] for r in rows], BLUE, "hash encoding")
    axes[1].set(xlabel="number of resolution levels", ylabel="seconds for 1,000 steps", title="Training time", ylim=(0, None))
    for ax in axes:
        ax.set_xticks(xs)
    fig.tight_layout()
    return save(fig, out, "fig4_levels.png")


def nerf(store: Store, pictures: Path, out: Path) -> str:
    index = store.get("pictures", "index")["nerf"]
    steps = [p["step"] for p in index["hash"]]                       # the strip shows the steps both methods have
    fig = plt.figure(figsize=(13, 5.4))
    grid = fig.add_gridspec(2, len(steps) + 4, width_ratios=[1] * (len(steps) + 1) + [0.25, 1.6, 1.6])
    truth = _load(pictures / "nerf" / "truth.png")
    for row, method in enumerate(METHODS_3D):
        for column, point in enumerate(p for p in index[method] if p["step"] in steps):
            ax = fig.add_subplot(grid[row, column])
            _show(ax, _load(pictures / "nerf" / f"{method}_{point['step']}.png"), f"step {point['step']}\n{point['psnr']:.1f} dB")
            if column == 0:
                ax.set_ylabel(METHOD_LABEL[method], color=INK)
        _show(fig.add_subplot(grid[row, len(steps)]), truth, "ground truth\n(held-out view)")
    ax = fig.add_subplot(grid[:, len(steps) + 2:])
    for method in METHODS_3D:
        c = store.get("nerf", method)["curve"]
        band(ax, c["seconds"], c["psnr"], METHOD_COLOUR[method], METHOD_LABEL[method])
    ax.set(xlabel="training time, seconds", ylabel="PSNR on held-out views, dB", title="Radiance field")
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Learning a 3-D scene from 24 photographs", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, out, "fig5_nerf.png")


def kernel(store: Store, pictures: Path, out: Path) -> str:
    k = store.get("kernel", "result")
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    if k.get("available"):
        row = k["throughput"][-1]
        keys = [key for key in row if key not in ("width", "height")]
        labels = {"torch_1_thread": "PyTorch\n1 thread", "c_textbook_1_thread": "C, textbook loop\n1 thread"}
        labels.update({key: f"C, vectorisable loop\n{key.split('_')[1]} thread{'s' if key.split('_')[1] != '1' else ''}"
                       for key in keys if key.startswith("c_") and "textbook" not in key})
        colours = [REFERENCE if key.startswith("torch") else BLUE for key in keys]
        ax.bar(range(len(keys)), [row[key] for key in keys], 0.55, color=colours)
        for i, key in enumerate(keys):
            ax.annotate(f"{row[key]:.2f}", (i, row[key]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=MUTED)
        ax.set_xticks(range(len(keys)), [labels[key] for key in keys])
        ax.set(ylabel="megapixels per second", title=f"Rendering the trained photo at {row['width']}x{row['height']}")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, out, "fig6_kernel.png")


def progress(store: Store, pictures: Path, out: Path) -> str:
    index = store.get("pictures", "index")
    points = index["methods"]["hash"]
    fig, axes = plt.subplots(1, len(points), figsize=(2.2 * len(points), 3.1))
    for ax, point in zip(axes, points):
        _show(ax, _load(pictures / index["photo"] / f"hash_{point['step']}.jpg"),
              f"step {point['step']}, {point['seconds']:.0f} s\n{point['psnr']:.1f} dB", crop=True)
    fig.suptitle("The hash encoding during training (close-up)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, out, "fig7_progress.png")


FIGURES = [reconstructions, training_curves, table_size, levels, nerf, kernel, progress]
_PALETTE = (ORANGE,)             # kept importable for new figures
