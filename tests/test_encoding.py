import math

import pytest
import torch

from ingp.encoding import PRIMES, EncodingConfig, FrequencyEncoding, HashEncoding, IdentityEncoding, build_encoding, level_resolutions
from ingp.field import Field, FieldConfig


def test_level_resolutions_grow_geometrically_between_the_ends():
    res = level_resolutions(EncodingConfig(levels=12, base_res=8, max_res=512))
    assert res[0] == 8 and res[-1] == 512 and len(res) == 12 and res == sorted(res)
    ratios = [b / a for a, b in zip(res[:-1], res[1:])]
    assert max(ratios) / min(ratios) < 1.15                                   # near-constant growth despite rounding
    assert level_resolutions(EncodingConfig(levels=1, base_res=16, max_res=64)) == [16]
    assert level_resolutions(EncodingConfig(levels=7, base_res=4, max_res=256)) == [4, 8, 16, 32, 64, 128, 256]


def test_coarse_levels_are_dense_and_fine_levels_hash():
    enc = HashEncoding(2, EncodingConfig(levels=6, base_res=4, max_res=128, log2_table=10))
    stats = enc.level_stats()
    assert [s["dense"] for s in stats] == [(s["resolution"] + 1) ** 2 <= 1024 for s in stats]
    assert stats[0]["dense"] and not stats[-1]["dense"]
    for s, table in zip(stats, enc.tables):
        assert table.shape == (s["rows"], 2) and s["rows"] == min(s["vertices"], 1024)
        assert s["vertices_per_row"] == pytest.approx(s["vertices"] / s["rows"])
    assert stats[-1]["vertices_per_row"] == pytest.approx(129 ** 2 / 1024)
    assert enc.out_dim == 12 and enc.tables[0].abs().max() <= 1e-4


@pytest.mark.parametrize("dim", [2, 3])
def test_dense_rows_are_unique_and_hashed_rows_follow_the_formula(dim):
    enc = HashEncoding(dim, EncodingConfig(levels=2, base_res=4, max_res=64, log2_table=9))
    axes = torch.meshgrid(*[torch.arange(5)] * dim, indexing="ij")
    vertices = torch.stack(axes, dim=-1).reshape(-1, dim)
    assert enc.dense[0] == (5 ** dim <= 512)
    if enc.dense[0]:
        assert enc.vertex_rows(0, vertices).unique().numel() == 5 ** dim       # one row per vertex: no collisions
    v = torch.tensor([[3, 41, 17][:dim], [60, 2, 9][:dim]])
    expected = []
    for row in v.tolist():
        h = 0
        for coordinate, prime in zip(row, PRIMES):
            h ^= coordinate * prime
        expected.append(h % 512)
    assert not enc.dense[1] and enc.vertex_rows(1, v).tolist() == expected
    rows = enc.vertex_rows(1, torch.randint(0, 65, (5000, dim), generator=torch.Generator().manual_seed(0)))
    assert rows.min() >= 0 and rows.max() < 512 and rows.unique().numel() > 480      # spreads over the table


def test_interpolation_reproduces_a_linear_function_and_is_exact_at_vertices():
    enc = HashEncoding(2, EncodingConfig(levels=1, features=1, base_res=4, max_res=4, log2_table=12))
    ys, xs = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
    with torch.no_grad():
        enc.tables[0][:, 0] = (2 * xs + 3 * ys).flatten().float()            # dense row = x + 5 y
    points = torch.rand(200, 2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(enc(points)[:, 0], 4 * (2 * points[:, 0] + 3 * points[:, 1]), atol=1e-4)
    corners = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.25]])
    assert enc(corners)[:, 0].tolist() == pytest.approx([0.0, 8.0, 12.0, 20.0, 7.0])


@pytest.mark.parametrize("dim", [2, 3])
def test_encoding_is_continuous_across_cell_boundaries(dim):
    enc = HashEncoding(dim, EncodingConfig(levels=4, base_res=4, max_res=32, log2_table=8))
    with torch.no_grad():
        for table in enc.tables:
            table.normal_(generator=torch.Generator().manual_seed(1))
    x = torch.rand(64, dim, generator=torch.Generator().manual_seed(2)) * 0.9 + 0.05
    x[:, 0] = 0.25                                                             # a vertex plane of every level
    left, right = x.clone(), x.clone()
    left[:, 0] -= 1e-5
    right[:, 0] += 1e-5
    assert (enc(left) - enc(right)).abs().max() < 2e-2
    nearest = HashEncoding(dim, EncodingConfig(levels=4, base_res=4, max_res=32, log2_table=8, interpolate=False))
    assert nearest(x).shape == (64, 8)


def test_nearest_lookup_is_piecewise_constant():
    enc = HashEncoding(2, EncodingConfig(levels=1, features=1, base_res=4, max_res=4, interpolate=False))
    with torch.no_grad():
        enc.tables[0][:, 0] = torch.arange(25).float()
    assert enc(torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.3, 0.0], [1.0, 1.0], [0.49, 0.51]]))[:, 0].tolist() == [0, 0, 1, 24, 12]


def test_gradients_reach_only_the_rows_that_were_looked_up():
    enc = HashEncoding(2, EncodingConfig(levels=1, features=1, base_res=8, max_res=8))
    enc(torch.tensor([[0.3, 0.3]])).sum().backward()
    touched = enc.tables[0].grad[:, 0].nonzero().flatten().tolist()
    assert touched == [2 + 9 * 2, 3 + 9 * 2, 2 + 9 * 3, 3 + 9 * 3]             # the four corners of cell (2, 2)
    assert enc.tables[0].grad.sum() == pytest.approx(1.0)                       # interpolation weights sum to one


def test_frequency_and_identity_encodings():
    freq = FrequencyEncoding(2, 3)
    x = torch.tensor([[0.25, 1.0]])
    out = freq(x)[0]
    assert freq.out_dim == 14 and out.shape == (14,)
    assert out[:2].tolist() == [-0.5, 1.0]
    assert out[2:8].tolist() == pytest.approx([math.sin(math.pi * 0.25 * 2 ** k) for k in range(3)] +
                                              [math.sin(math.pi * 2 ** k) for k in range(3)], abs=1e-5)
    assert IdentityEncoding(3)(torch.tensor([[0.0, 0.5, 1.0]])).tolist() == [[-1.0, 0.0, 1.0]]
    assert isinstance(build_encoding(2, EncodingConfig("identity")), IdentityEncoding)
    assert isinstance(build_encoding(3, EncodingConfig("frequency", frequencies=4)), FrequencyEncoding)
    assert isinstance(build_encoding(3, EncodingConfig("hash")), HashEncoding)


def test_configs_are_validated():
    for bad in (dict(kind="wavelet"), dict(levels=0), dict(log2_table=30), dict(base_res=64, max_res=8), dict(features=0)):
        with pytest.raises(ValueError):
            EncodingConfig(**bad)
    with pytest.raises(ValueError):
        HashEncoding(4, EncodingConfig())
    with pytest.raises(ValueError):
        FieldConfig(hidden=0)


def test_field_shapes_parameter_counts_and_seeding():
    cfg = EncodingConfig(levels=4, base_res=4, max_res=32, log2_table=8)
    field = Field(2, 3, cfg, FieldConfig(hidden=16, layers=2))
    assert field(torch.rand(7, 2)).shape == (7, 3)
    counts = field.param_counts()
    assert counts["encoding"] == sum(t.numel() for t in field.encoding.tables) and counts["mlp"] == (8 * 16 + 16) + (16 * 16 + 16) + (16 * 3 + 3)
    assert counts["total"] == counts["encoding"] + counts["mlp"] == sum(p.numel() for p in field.parameters())
    assert Field(2, 3, EncodingConfig("frequency")).param_counts()["encoding"] == 0
    a, b, c = (Field(2, 3, cfg, FieldConfig(hidden=16, seed=s)) for s in (0, 0, 1))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))
