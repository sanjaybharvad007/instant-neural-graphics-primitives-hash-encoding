"""Train the registry in parallel, skipping runs that are already done."""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import torch

from ingp.store import Store
from ingp.train import RunConfig, fit


def finished(cfg: RunConfig, runs_dir: Path) -> dict | None:
    """The stored result of a run, or None. A stored run with a different config is an error, not a cache hit."""
    path = Path(runs_dir) / cfg.name / "result.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result["config"] != cfg.to_dict():
        raise RuntimeError(f"run {cfg.name!r} exists with a different config; delete {path.parent} to retrain it")
    return result


def _train_one(args: tuple[dict, str]) -> tuple[str, dict]:
    torch.set_num_threads(1)                     # one thread per process: repeatable, and no oversubscription
    cfg = RunConfig.from_dict(args[0])
    return cfg.name, fit(cfg, Path(args[1]) / cfg.name)


def run_all(sweeps: dict[str, list[RunConfig]], runs_dir: Path, store: Store, workers: int = 2, quiet: bool = False) -> int:
    """Train what is missing and record everything in the store. Returns how many runs were trained."""
    runs_dir = Path(runs_dir)
    sweep_of = {cfg.name: sweep for sweep, cfgs in sweeps.items() for cfg in cfgs}
    todo = []
    for cfgs in sweeps.values():
        for cfg in cfgs:
            result = finished(cfg, runs_dir)
            if result is None:
                todo.append(cfg)
            else:
                store.put_run(cfg.name, sweep_of[cfg.name], result)
    if todo:
        with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
            jobs = [(cfg.to_dict(), str(runs_dir)) for cfg in todo]
            for done, (name, result) in enumerate(pool.imap_unordered(_train_one, jobs), 1):
                store.put_run(name, sweep_of[name], result)          # stored as each run finishes, so a crash loses little
                if not quiet:
                    print(f"trained {name} ({done}/{len(todo)}, {result['seconds']}s)", flush=True)
    return len(todo)
