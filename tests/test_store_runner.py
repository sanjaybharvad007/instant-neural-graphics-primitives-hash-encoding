import pytest

from ingp.encoding import EncodingConfig
from ingp.field import FieldConfig
from ingp.registry import BASELINE_LEVELS, BASELINE_TABLE, HASH_2D, IMAGE_METHODS, SEEDS, all_runs, seeds_of
from ingp.runner import finished, run_all
from ingp.store import Store
from ingp.tasks import TaskConfig
from ingp.train import RunConfig, TrainConfig


def tiny(name, **encoding):
    return RunConfig(name, TaskConfig("sdf"), EncodingConfig(**{"levels": 2, "base_res": 4, "max_res": 8, "log2_table": 8, **encoding}),
                     FieldConfig(hidden=8), TrainConfig(steps=3, batch=64, eval_at=(3,)))


def test_store_roundtrips_runs_and_measurements(tmp_path):
    store = Store(tmp_path / "deep" / "r.sqlite")
    store.put_run("a", "encodings", {"config": {"name": "a"}, "scores": {"psnr": 30.0}})
    store.put_run("b", "nerf", {"config": {"name": "b"}, "scores": {}})
    assert [r["name"] for r in store.runs()] == ["a", "b"] and [r["name"] for r in store.runs("nerf")] == ["b"]
    assert store.run("a")["scores"] == {"psnr": 30.0} and store.run("a")["sweep"] == "encodings"
    store.put("exp", "k", {"x": [1, 2.5, None]})
    store.put("exp", "k", {"x": [3]})
    assert store.get("exp", "k") == {"x": [3]} and store.experiment("exp") == {"k": {"x": [3]}} and store.experiment("none") == {}
    for missing in (lambda: store.get("exp", "nope"), lambda: store.run("nope")):
        with pytest.raises(KeyError):
            missing()
    with pytest.raises(ValueError):
        store.query("DELETE FROM runs")
    assert store.query("SELECT COUNT(*) FROM runs") == [(2,)]


def test_runner_trains_in_parallel_caches_and_rejects_changed_configs(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    sweeps = {"sdf": [tiny("a"), tiny("b")], "levels": [tiny("c", levels=3)]}
    assert run_all(sweeps, tmp_path / "runs", store, workers=2, quiet=True) == 3
    assert {r["name"]: r["sweep"] for r in store.runs()} == {"a": "sdf", "b": "sdf", "c": "levels"}
    assert (tmp_path / "runs" / "c" / "model.pt").exists()
    assert finished(tiny("a"), tmp_path / "runs")["scores"] == store.run("a")["scores"] and finished(tiny("z"), tmp_path / "runs") is None
    fresh = Store(tmp_path / "other.sqlite")
    assert run_all(sweeps, tmp_path / "runs", fresh, quiet=True) == 0 and len(fresh.runs()) == 3
    with pytest.raises(RuntimeError, match="different config"):
        run_all({"sdf": [tiny("a", log2_table=9)]}, tmp_path / "runs", store, quiet=True)


def test_registry_shape_and_single_changes():
    sweeps = all_runs()
    names = [cfg.name for cfgs in sweeps.values() for cfg in cfgs]
    assert len(names) == len(set(names)) == 66
    assert {k: len(v) for k, v in sweeps.items()} == {"encodings": 24, "table_size": 15, "levels": 12, "interpolation": 3, "sdf": 6, "nerf": 6}
    base = {cfg.train.seed: cfg for cfg in sweeps["encodings"] if cfg.name.startswith("china-hash-s")}
    assert len(base) == len(SEEDS) and all(c.encoding == HASH_2D for c in base.values())
    assert HASH_2D.levels == BASELINE_LEVELS and HASH_2D.log2_table == BASELINE_TABLE
    for sweep in ("table_size", "levels", "interpolation"):
        for cfg in sweeps[sweep]:
            ref, mine = base[cfg.train.seed].to_dict(), cfg.to_dict()
            assert cfg.field.seed == cfg.train.seed and ref["task"] == mine["task"] and ref["field"] == mine["field"]
            changed = [k for k in ref["encoding"] if ref["encoding"][k] != mine["encoding"][k]]
            assert len(changed) == 1, (cfg.name, changed)
            assert {k: v for k, v in ref["train"].items() if k != "keep_snapshots"} == {k: v for k, v in mine["train"].items() if k != "keep_snapshots"}
    assert all(cfg.train.keep_snapshots == (cfg.train.seed == 0) for cfg in sweeps["encodings"] + sweeps["nerf"])
    every = set(names)
    for setting in [f"china-{m}" for m in IMAGE_METHODS] + ["china-hash-T10", "china-hash-L16", "china-hash-nearest", "sdf-hash", "nerf-frequency"]:
        assert set(seeds_of(setting)) <= every
