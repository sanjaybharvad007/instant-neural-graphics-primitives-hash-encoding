"""The C kernel must compute the same image as the PyTorch field."""
import struct

import pytest
import torch

from ingp.encoding import EncodingConfig
from ingp.export import MAGIC, build_kernel, compiler, export_field, read_ppm, run_kernel, torch_render
from ingp.field import Field, FieldConfig

pytestmark = pytest.mark.skipif(compiler() is None, reason="no C compiler")


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    return build_kernel(tmp_path_factory.mktemp("kernel"))


def random_field(interpolate=True, log2_table=8, layers=2):
    cfg = EncodingConfig(levels=5, base_res=4, max_res=64, log2_table=log2_table, interpolate=interpolate)
    field = Field(2, 3, cfg, FieldConfig(hidden=16, layers=layers, seed=3))
    with torch.no_grad():
        for table in field.encoding.tables:                                   # large values, so any indexing error is visible
            table.uniform_(-1, 1, generator=torch.Generator().manual_seed(4))
        field.mlp[-1].bias.fill_(0.5)
    return field


@pytest.mark.parametrize("interpolate", [True, False])
@pytest.mark.parametrize("log2_table", [6, 14])                               # every level hashed; every level dense
@pytest.mark.parametrize("layers", [1, 3])
def test_kernel_matches_pytorch(binary, tmp_path, interpolate, log2_table, layers):
    field = random_field(interpolate, log2_table, layers)
    assert all(field.encoding.dense) == (log2_table == 14)
    export_field(field, tmp_path / "m.bin")
    image, stats = run_kernel(binary, tmp_path / "m.bin", 97, 61)
    reference = torch_render(field, 97, 61)
    assert image.shape == reference.shape == (61, 97, 3)
    difference = (image.int() - reference.int()).abs()
    assert difference.max() <= 1 and (difference > 0).float().mean() < 0.01    # rounding at the half-level boundary only
    assert reference.float().std() > 8                                        # the image is not flat, so the check means something
    assert stats["pixels"] == 97 * 61 and stats["threads"] == 1 and stats["mpix_per_s"] > 0


def test_textbook_and_vectorisable_mlp_loops_agree(binary, tmp_path):
    textbook = build_kernel(tmp_path, textbook_mlp=True)
    assert textbook.name == "hashgrid_textbook" and textbook != binary
    export_field(random_field(layers=3), tmp_path / "m.bin")
    fast, _ = run_kernel(binary, tmp_path / "m.bin", 80, 60, out=tmp_path / "fast.ppm")
    slow, _ = run_kernel(textbook, tmp_path / "m.bin", 80, 60, out=tmp_path / "slow.ppm")
    difference = (fast.int() - slow.int()).abs()
    assert difference.max() <= 1 and (difference > 0).float().mean() < 0.01    # same numbers summed in a different order


def test_threads_do_not_change_the_image(binary, tmp_path):
    export_field(random_field(), tmp_path / "m.bin")
    one, _ = run_kernel(binary, tmp_path / "m.bin", 64, 48, threads=1, out=tmp_path / "a.ppm")
    two, stats = run_kernel(binary, tmp_path / "m.bin", 64, 48, threads=2, repeats=2, out=tmp_path / "b.ppm")
    assert torch.equal(one, two) and stats["threads"] == 2 and torch.equal(read_ppm(tmp_path / "a.ppm"), one)


def test_export_layout_and_rejections(binary, tmp_path):
    field = random_field()
    size = export_field(field, tmp_path / "m.bin")
    blob = (tmp_path / "m.bin").read_bytes()
    assert len(blob) == size == 28 + sum(12 + 4 * t.numel() for t in field.encoding.tables) + sum(
        8 + 4 * (m.weight.numel() + m.bias.numel()) for m in field.mlp if isinstance(m, torch.nn.Linear))
    assert struct.unpack("<I6i", blob[:28]) == (MAGIC, 2, 5, 2, 256, 3, 1)
    with pytest.raises(ValueError):
        export_field(Field(2, 3, EncodingConfig("frequency")), tmp_path / "x.bin")
    with pytest.raises(ValueError):
        export_field(Field(3, 1, EncodingConfig(levels=2, base_res=4, max_res=8)), tmp_path / "x.bin")
    (tmp_path / "bad.bin").write_bytes(b"nonsense" * 8)
    import subprocess
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run_kernel(binary, tmp_path / "bad.bin", 8, 8)
    assert b"bad magic" in failure.value.stderr.encode() if isinstance(failure.value.stderr, str) else failure.value.stderr
    (tmp_path / "short.bin").write_bytes(blob[:100])
    with pytest.raises(subprocess.CalledProcessError):
        run_kernel(binary, tmp_path / "short.bin", 8, 8)
