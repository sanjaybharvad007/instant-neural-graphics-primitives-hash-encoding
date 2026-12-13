"""The model and numbers committed under results/ must agree with each other and with the README."""
import importlib.util
import json
from pathlib import Path

import pytest

from ingp.export import compiler
from ingp.tasks import ImageTask, TaskConfig
from ingp.train import load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

pytestmark = pytest.mark.skipif(not (RESULTS / "models").exists(), reason="results/ not generated yet")


def script():
    spec = importlib.util.spec_from_file_location("render", ROOT / "scripts" / "render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shipped_model_reproduces_its_stored_score():
    field, stored = load(RESULTS / "models" / "china-hash")
    assert stored["config"]["name"] == "china-hash-s0"
    assert ImageTask(TaskConfig("image", "china")).evaluate(field)["psnr"] == pytest.approx(stored["scores"]["psnr"], abs=1e-3)
    summary = json.loads((RESULTS / "summary.json").read_text())
    assert summary["runs"]["china-hash-s0"]["scores"] == stored["scores"]


def test_render_script_at_native_and_higher_resolution(tmp_path, capsys):
    s = script()
    image, seconds = s.render(320)
    assert image.shape == (214, 320, 3) and seconds > 0
    assert s.main(["--width", "200", "--out", str(tmp_path / "x.png")]) == 0
    assert (tmp_path / "x.png").stat().st_size > 5_000 and "megapixels per second" in capsys.readouterr().out


@pytest.mark.skipif(compiler() is None, reason="no C compiler")
def test_c_engine_matches_pytorch_on_the_shipped_model():
    s = script()
    a, _ = s.render(256, "torch")
    b, _ = s.render(256, "c", threads=2)
    difference = (a.int() - b.int()).abs()
    assert difference.max() <= 1 and (difference > 0).float().mean() < 0.01


def test_results_are_complete_and_shown_in_the_readme():
    summary = json.loads((RESULTS / "summary.json").read_text())
    assert len(summary["runs"]) == 66 and len(summary["experiments"]) == 8
    figures = sorted(p.name for p in (RESULTS / "figures").glob("*.png"))
    assert len(figures) == 7
    readme = (ROOT / "README.md").read_text()
    for name in figures:
        assert f"results/figures/{name}" in readme, f"{name} is not shown in the README"
    index = json.loads((RESULTS / "viewer_data.json").read_text())
    for method, snapshots in index["methods"].items():
        for snap in snapshots:
            assert (RESULTS / "pictures" / index["photo"] / f"{method}_{snap['step']}.jpg").exists()
