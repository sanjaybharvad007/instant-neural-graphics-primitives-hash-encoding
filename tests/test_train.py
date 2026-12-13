import json

import pytest
import torch

from ingp.encoding import EncodingConfig
from ingp.field import FieldConfig
from ingp.tasks import TaskConfig
from ingp.train import RunConfig, TrainConfig, build, fit, load


def tiny(name="t", kind="image", encoding=None, **train):
    encoding = encoding or EncodingConfig(levels=6, base_res=8, max_res=128, log2_table=12)
    task = TaskConfig(kind) if kind == "image" else TaskConfig(kind, views=4, view_size=12, samples=12)
    return RunConfig(name, task, encoding, FieldConfig(hidden=16), TrainConfig(**{"steps": 40, "batch": 2048, "eval_at": (10, 40), **train}))


def test_fit_records_a_curve_and_improves(tmp_path):
    result = fit(tiny(steps=120, eval_at=(10, 120), keep_snapshots=True), tmp_path / "t")
    history = result["history"]
    assert [h["step"] for h in history] == [10, 120] and history[1]["psnr"] > history[0]["psnr"] + 2
    assert 0 < history[0]["seconds"] < history[1]["seconds"] == pytest.approx(result["seconds"], abs=0.01)
    assert result["scores"] == {"psnr": history[-1]["psnr"]} and result["params"]["total"] > result["params"]["mlp"] > 0
    assert len(result["levels"]) == 6 and result["levels"][-1]["resolution"] == 128
    snapshots = torch.load(tmp_path / "t" / "snapshots.pt", weights_only=True)
    assert sorted(snapshots) == [10, 120] and snapshots[120].shape == (427, 640, 3) and snapshots[120].dtype == torch.uint8
    field, stored = load(tmp_path / "t")
    assert stored == result == json.loads((tmp_path / "t" / "result.json").read_text())
    _, task = build(tiny())
    assert task.evaluate(field)["psnr"] == pytest.approx(result["scores"]["psnr"], abs=1e-4)


def test_hash_encoding_beats_raw_coordinates_at_equal_steps():
    hashed = fit(tiny(steps=150, eval_at=(150,)))
    raw = fit(tiny(encoding=EncodingConfig("identity"), steps=150, eval_at=(150,)))
    assert hashed["scores"]["psnr"] > raw["scores"]["psnr"] + 3
    assert raw["levels"] is None and raw["params"]["encoding"] == 0


def test_fit_is_reproducible_and_seeded():
    a, b = fit(tiny()), fit(tiny())
    strip = lambda r: [{k: v for k, v in h.items() if k != "seconds"} for h in r["history"]]          # noqa: E731
    assert strip(a) == strip(b)
    other = RunConfig("t", tiny().task, tiny().encoding, FieldConfig(hidden=16, seed=1), TrainConfig(steps=40, batch=2048, eval_at=(10, 40), seed=1))
    assert strip(fit(other)) != strip(a)


@pytest.mark.parametrize("kind,metric", [("sdf", "iou"), ("nerf", "psnr")])
def test_3d_tasks_train_without_snapshots_by_default(kind, metric, tmp_path):
    encoding = EncodingConfig(levels=4, base_res=4, max_res=32, log2_table=10)
    result = fit(tiny(kind=kind, encoding=encoding, steps=15, batch=256, eval_at=(15,)), tmp_path / kind)
    assert metric in result["scores"] and not (tmp_path / kind / "snapshots.pt").exists()
    field, _ = load(tmp_path / kind)
    assert field.dim_in == 3 and field.dim_out == (1 if kind == "sdf" else 4)


def test_config_roundtrip_and_validation():
    cfg = tiny(lr=3e-3)
    assert RunConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    for bad in (dict(steps=0), dict(lr=0.0), dict(batch=0)):
        with pytest.raises(ValueError):
            TrainConfig(**bad)
    assert [h["step"] for h in fit(tiny(steps=30, eval_at=(10, 500)))["history"]] == [10, 30]       # always evaluates at the end
