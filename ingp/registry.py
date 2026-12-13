"""Every run in the study.

The baseline is the hash encoding with 12 levels, 2 features per vertex, tables of 2^15 rows and a 2x64 MLP,
fitted to the 'china' photo. Sweeps change one of those. Each setting is repeated for three seeds, which
set the initial weights and the order of training samples.
"""
from __future__ import annotations

from dataclasses import replace

from ingp.encoding import EncodingConfig
from ingp.field import FieldConfig
from ingp.tasks import IMAGES, TaskConfig
from ingp.train import RunConfig, TrainConfig

SEEDS = (0, 1, 2)
TABLE_SIZES = (10, 12, 14, 16, 18)            # log2 rows; the baseline is 15
LEVEL_COUNTS = (2, 4, 8, 16)                  # the baseline is 12
BASELINE_TABLE, BASELINE_LEVELS = 15, 12

HASH_2D = EncodingConfig("hash", levels=BASELINE_LEVELS, log2_table=BASELINE_TABLE, base_res=8, max_res=512)
HASH_3D = EncodingConfig("hash", levels=8, log2_table=15, base_res=4, max_res=128)
SMALL, LARGE = FieldConfig(hidden=64, layers=2), FieldConfig(hidden=256, layers=4)

# name -> (encoding, MLP, learning rate, steps). The learning rate is the better of a small grid for each (docs/EXPERIMENT_LOG.md).
IMAGE_METHODS = {
    "identity": (EncodingConfig("identity"), SMALL, 1e-2, 1000),
    "frequency": (EncodingConfig("frequency"), SMALL, 1e-2, 1000),
    "frequency_big": (EncodingConfig("frequency"), LARGE, 3e-3, 600),      # about as many parameters as the hash model
    "hash": (HASH_2D, SMALL, 1e-2, 1000),
}
METHODS_3D = {"frequency": (EncodingConfig("frequency", frequencies=6), SMALL, 3e-3), "hash": (HASH_3D, SMALL, 1e-2)}


def _run(name: str, task: TaskConfig, encoding: EncodingConfig, field: FieldConfig, seed: int, **train) -> RunConfig:
    train.setdefault("keep_snapshots", seed == 0)
    return RunConfig(f"{name}-s{seed}", task, encoding, replace(field, seed=seed), TrainConfig(seed=seed, **train))


def image_run(photo: str, method: str, seed: int) -> RunConfig:
    encoding, field, lr, steps = IMAGE_METHODS[method]
    return _run(f"{photo}-{method}", TaskConfig("image", photo), encoding, field, seed, lr=lr, steps=steps)


def hash_variant(label: str, seed: int, **changes) -> RunConfig:
    """The baseline photo fit with one hash-encoding setting changed."""
    return _run(f"china-hash-{label}", TaskConfig("image", "china"), replace(HASH_2D, **changes), SMALL, seed, lr=1e-2,
                steps=1000, keep_snapshots=False)


def run_3d(kind: str, method: str, seed: int) -> RunConfig:
    encoding, field, lr = METHODS_3D[method]
    if kind == "sdf":
        return _run(f"sdf-{method}", TaskConfig("sdf"), encoding, field, seed, lr=lr, steps=1000)
    # the frequency model is about four times cheaper per step, so it gets four times the steps: equal training time
    steps = 400 if method == "hash" else 1800
    return _run(f"nerf-{method}", TaskConfig("nerf"), encoding, field, seed, lr=lr, steps=steps, batch=1024,
                eval_at=tuple(s for s in (25, 50, 100, 200, 400, 800, 1200, 1800) if s <= steps))


def all_runs() -> dict[str, list[RunConfig]]:
    return {
        "encodings": [image_run(p, m, s) for p in IMAGES for m in IMAGE_METHODS for s in SEEDS],
        "table_size": [hash_variant(f"T{t}", s, log2_table=t) for t in TABLE_SIZES for s in SEEDS],
        "levels": [hash_variant(f"L{n}", s, levels=n) for n in LEVEL_COUNTS for s in SEEDS],
        "interpolation": [hash_variant("nearest", s, interpolate=False) for s in SEEDS],
        "sdf": [run_3d("sdf", m, s) for m in METHODS_3D for s in SEEDS],
        "nerf": [run_3d("nerf", m, s) for m in METHODS_3D for s in SEEDS],
    }


def seeds_of(name: str) -> list[str]:
    """Run names, one per seed, for a setting such as 'china-hash', 'china-hash-T12' or 'nerf-frequency'."""
    return [f"{name}-s{s}" for s in SEEDS]
