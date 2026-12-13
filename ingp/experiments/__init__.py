"""The eight experiments. Each writes its measurements to the store under its own name."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from ingp.experiments import fitting
from ingp.experiments.kernel import kernel
from ingp.experiments.pictures import pictures
from ingp.store import Store

EXPERIMENTS = {
    "encodings": fitting.encodings,            # E1
    "table_size": fitting.table_size,          # E2
    "levels": fitting.levels,                  # E3
    "interpolation": fitting.interpolation,    # E4
    "sdf": fitting.sdf,                        # E5
    "nerf": fitting.nerf,                      # E6
    "kernel": kernel,                          # E7
    "pictures": pictures,                      # E8
}


def run_experiments(store: Store, runs_dir: Path, only: list[str] | None = None, quiet: bool = False, **overrides) -> list[str]:
    """Run all experiments, or those named. ``overrides`` maps an experiment name to keyword arguments for it."""
    torch.set_num_threads(1)
    unknown = set(only or []) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"unknown experiments {sorted(unknown)}; choose from {list(EXPERIMENTS)}")
    names = [n for n in EXPERIMENTS if not only or n in only]
    for name in names:
        started = time.perf_counter()
        EXPERIMENTS[name](store, Path(runs_dir), **overrides.get(name, {}))
        if not quiet:
            print(f"experiment {name} done in {time.perf_counter() - started:.1f}s", flush=True)
    return names
