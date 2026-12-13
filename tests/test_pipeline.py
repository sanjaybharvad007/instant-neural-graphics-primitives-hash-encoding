"""End to end on a miniature registry: train every sweep, run all eight experiments, build the report."""
import json
from dataclasses import replace

import pytest

from ingp import registry
from ingp.cli import main as cli_main
from ingp.experiments import EXPERIMENTS, run_experiments
from ingp.experiments.common import seconds_to_reach, value_at_time
from ingp.export import compiler
from ingp.report import build_report
from ingp.report.tables import num, table
from ingp.runner import run_all
from ingp.stats import summarise
from ingp.store import Store


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    store = Store(root / "results" / "results.sqlite")

    def shrink(cfg):
        task = replace(cfg.task, views=4, view_size=12, samples=12) if cfg.task.kind == "nerf" else cfg.task
        return replace(cfg, task=task, field=replace(cfg.field, hidden=16, layers=2),
                       train=replace(cfg.train, steps=12, batch=512, eval_at=(4, 12)))

    sweeps = {sweep: [shrink(cfg) for cfg in cfgs] for sweep, cfgs in registry.all_runs().items()}
    run_all(sweeps, root / "runs", store, workers=2, quiet=True)
    names = run_experiments(store, root / "runs", quiet=True, kernel={"scales": (1,), "repeats": 1},
                            pictures={"out_dir": root / "results" / "pictures"})
    figures = build_report(store, root / "runs", root / "results", quiet=True)
    return root, store, names, figures


def test_every_experiment_ran_and_stored_something(pipeline):
    _, store, names, _ = pipeline
    assert names == list(EXPERIMENTS) and len(names) == 8
    for name in names:
        assert store.experiment(name), name


def test_summaries_agree_with_the_runs_behind_them(pipeline):
    _, store, _, _ = pipeline
    china = store.get("encodings", "china")
    assert list(china) == ["identity", "frequency", "frequency_big", "hash"]
    per_seed = [store.run(f"china-hash-s{s}")["scores"]["psnr"] for s in registry.SEEDS]
    assert china["hash"]["psnr"] == summarise(per_seed) and china["hash"]["curve"]["step"] == [4, 12]
    assert china["hash"]["params"]["encoding"] > 0 == china["frequency"]["params"]["encoding"]
    assert china["hash"]["hash_psnr_at_same_time"] == pytest.approx(china["hash"]["psnr"]["mean"])
    sizes = sorted(store.experiment("table_size").values(), key=lambda r: r["log2_table"])
    assert [r["log2_table"] for r in sizes] == [10, 12, 14, 15, 16, 18]
    assert [r["hashed_levels"] for r in sizes] == sorted([r["hashed_levels"] for r in sizes], reverse=True)
    assert sizes[0]["finest_vertices_per_row"] == pytest.approx(513 ** 2 / 1024) and sizes[-1]["finest_vertices_per_row"] == pytest.approx(513 ** 2 / 2 ** 18)
    assert store.get("table_size", "15")["psnr"] == china["hash"]["psnr"] == store.get("levels", "12")["psnr"] == store.get("interpolation", "linear")["psnr"]
    assert sorted(int(k) for k in store.experiment("levels")) == [2, 4, 8, 12, 16]
    assert set(store.experiment("sdf")) == {"frequency", "hash"} and set(store.experiment("nerf")) == {"frequency", "hash", "comparison"}
    comparison = store.get("nerf", "comparison")
    assert set(comparison["seconds_to_target"]) == {"frequency", "hash"} and comparison["hash_end_seconds"] > 0
    assert "surface_error" in store.get("sdf", "hash") and len(store.get("nerf", "hash")["curve"]["psnr"]) == 2


@pytest.mark.skipif(compiler() is None, reason="no C compiler")
def test_kernel_experiment_agrees_with_pytorch(pipeline):
    _, store, _, _ = pipeline
    k = store.get("kernel", "result")
    assert k["available"] and k["max_level_difference"] <= 1 and k["pixels_differing"] < 0.01
    row = k["throughput"][0]
    assert (row["width"], row["height"]) == (640, 427) and row["torch_1_thread"] > 0 and row["c_1_thread"] > 0 and row["c_textbook_1_thread"] > 0


def test_pictures_and_report_files(pipeline):
    root, store, _, figures = pipeline
    results = root / "results"
    index = store.get("pictures", "index")
    assert [p["step"] for p in index["methods"]["hash"]] == [4, 12] and set(index["nerf"]) == {"frequency", "hash"}
    for method in registry.IMAGE_METHODS:
        assert (results / "pictures" / "china" / f"{method}_12.jpg").stat().st_size > 2_000
    assert (results / "pictures" / "china" / "truth.jpg").exists() and (results / "pictures" / "nerf" / "hash_12.png").exists()
    assert len(figures) == 7
    for name in figures:
        assert (results / "figures" / name).stat().st_size > 8_000, name
    text = (results / "tables.md").read_text()
    for heading in ("## Encodings on photos (E1)", "## Table size (E2)", "## Number of levels (E3)", "## Interpolation (E4)",
                    "## Signed-distance shape (E5)", "## Radiance field (E6)", "## C inference kernel (E7)", "## Runs"):
        assert heading in text, heading
    summary = json.loads((results / "summary.json").read_text())
    assert set(summary["experiments"]) == set(EXPERIMENTS) and len(summary["runs"]) == 66
    assert json.loads((results / "viewer_data.json").read_text()) == index


def test_curve_helpers_and_formatting():
    curve = {"seconds": [1.0, 3.0, 7.0], "psnr": [{"mean": 10.0}, {"mean": 20.0}, {"mean": 22.0}]}
    assert seconds_to_reach(curve, "psnr", 15.0) == pytest.approx(2.0) and seconds_to_reach(curve, "psnr", 5.0) == 1.0
    assert seconds_to_reach(curve, "psnr", 30.0) is None and seconds_to_reach(curve, "psnr", 21.0) == pytest.approx(5.0)
    assert value_at_time(curve, "psnr", 2.0) == pytest.approx(15.0) and value_at_time(curve, "psnr", 100.0) == 22.0
    assert value_at_time(curve, "psnr", 0.5) is None
    assert num({"mean": 30.44, "min": 30.3, "max": 30.5}) == "30.4 (30.3–30.5)" and num(None) == "–" and num(1.234, 2) == "1.23"
    assert table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---:|\n| 1 | 2 |"


def test_unknown_experiment_and_cli(pipeline, capsys):
    root, store, _, _ = pipeline
    with pytest.raises(ValueError, match="unknown experiments"):
        run_experiments(store, root / "runs", only=["nope"])
    assert run_experiments(store, root / "runs", only=["levels"], quiet=True) == ["levels"]
    cli_main(["list", "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results")])
    out = capsys.readouterr().out
    assert "china-hash-s0" in out and "psnr" in out and "nerf-frequency-s2" in out and "iou" in out
