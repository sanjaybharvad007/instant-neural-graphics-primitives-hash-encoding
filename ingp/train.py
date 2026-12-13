"""Fit a field to a task, recording quality against both steps and wall-clock training time."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field as dataclass_field
from pathlib import Path

import torch

from ingp.encoding import EncodingConfig, HashEncoding
from ingp.field import Field, FieldConfig
from ingp.tasks import TaskConfig, build_task


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    batch: int = 16384            # pixels, points or (for nerf) rays per step
    lr: float = 1e-2
    eval_at: tuple[int, ...] = (25, 50, 100, 200, 400, 700, 1000)
    keep_snapshots: bool = False  # save the field's prediction at every evaluation point (large for photos)
    seed: int = 0

    def __post_init__(self):
        if self.steps < 1 or self.batch < 1 or self.lr <= 0:
            raise ValueError("steps, batch and lr must be positive")


@dataclass(frozen=True)
class RunConfig:
    name: str
    task: TaskConfig = dataclass_field(default_factory=TaskConfig)
    encoding: EncodingConfig = dataclass_field(default_factory=EncodingConfig)
    field: FieldConfig = dataclass_field(default_factory=FieldConfig)
    train: TrainConfig = dataclass_field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["train"]["eval_at"] = list(self.train.eval_at)
        return d

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        train = dict(d["train"], eval_at=tuple(d["train"]["eval_at"]))
        return RunConfig(d["name"], TaskConfig(**d["task"]), EncodingConfig(**d["encoding"]), FieldConfig(**d["field"]),
                         TrainConfig(**train))


def build(cfg: RunConfig, task=None) -> tuple[Field, object]:
    task = task or build_task(cfg.task)
    return Field(task.dim_in, task.dim_out, cfg.encoding, cfg.field), task


def fit(cfg: RunConfig, out_dir: Path | None = None, task=None) -> dict:
    """Train one run. ``seconds`` in the history counts optimisation only, never evaluation.

    Returns (and optionally writes) the config, the quality curve, final scores and parameter counts.
    With ``out_dir``, also saves the weights and, if asked, the field's prediction at every evaluation point.
    """
    field, task = build(cfg, task)
    # the paper's optimiser settings: a small epsilon so that rarely-touched table rows still take full-sized steps
    optimizer = torch.optim.Adam(field.parameters(), lr=cfg.train.lr, betas=(0.9, 0.99), eps=1e-15)
    generator = torch.Generator().manual_seed(cfg.train.seed)
    eval_at = sorted({s for s in cfg.train.eval_at if s <= cfg.train.steps} | {cfg.train.steps})
    history, snapshots, elapsed = [], {}, 0.0
    for step in range(1, cfg.train.steps + 1):
        started = time.perf_counter()
        loss = task.loss(field, cfg.train.batch, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        elapsed += time.perf_counter() - started
        if step in eval_at:
            history.append({"step": step, "seconds": round(elapsed, 3), "loss": float(loss.detach()), **task.evaluate(field)})
            if out_dir is not None and cfg.train.keep_snapshots:
                snapshots[step] = task.predict(field).clone()
    result = {"config": cfg.to_dict(), "history": history, "scores": {k: v for k, v in history[-1].items() if k not in ("step", "seconds", "loss")},
              "params": field.param_counts(), "seconds": round(elapsed, 2),
              "levels": field.encoding.level_stats() if isinstance(field.encoding, HashEncoding) else None}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(field.state_dict(), out_dir / "model.pt")
        if snapshots:
            torch.save({step: (s * 255).round().to(torch.uint8) if s.dim() == 3 else s for step, s in snapshots.items()}, out_dir / "snapshots.pt")
        (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result


def load(run_dir: Path | str) -> tuple[Field, dict]:
    """A trained field and its stored result."""
    result = json.loads((Path(run_dir) / "result.json").read_text())
    cfg = RunConfig.from_dict(result["config"])
    dims = {"image": (2, 3), "sdf": (3, 1), "nerf": (3, 4)}[cfg.task.kind]
    field = Field(*dims, cfg.encoding, cfg.field)
    field.load_state_dict(torch.load(Path(run_dir) / "model.pt", weights_only=True))
    return field.eval(), result
