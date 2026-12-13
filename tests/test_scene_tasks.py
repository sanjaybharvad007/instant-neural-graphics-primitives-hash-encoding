import math

import pytest
import torch

from ingp import scene
from ingp.encoding import EncodingConfig
from ingp.field import Field, FieldConfig
from ingp.render import ray_box, render_image, render_rays
from ingp.tasks import ImageTask, NerfTask, SdfTask, TaskConfig, build_task, load_photo, psnr, radiance_from


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_psnr_values():
    target = torch.full((4, 4, 3), 0.5)
    assert psnr(target, target) == float("inf")
    assert psnr(target + 0.1, target) == pytest.approx(20.0, abs=1e-4)
    assert psnr(target + 0.01, target) == pytest.approx(40.0, abs=1e-3)
    assert psnr(torch.full((4, 4, 3), 7.0), torch.ones(4, 4, 3)) == float("inf")         # predictions are clamped to [0, 1]


def test_signed_distance_properties():
    inside = torch.tensor([[0.5, 0.5, 0.60], [0.76, 0.5, 0.42], [0.5, 0.5, 0.22]])       # sphere, torus tube, box
    assert (scene.signed_distance(inside) < 0).all()
    assert scene.shape_distances(inside).argmin(dim=1).tolist() == [1, 0, 2]
    assert (scene.signed_distance(torch.tensor([[0.05, 0.05, 0.95], [0.5, 0.5, 0.95]])) > 0).all()
    assert scene.signed_distance(torch.tensor([[0.5, 0.5, 0.60 + 0.13 + 0.1]])) == pytest.approx(0.1, abs=1e-5)
    p = torch.rand(4000, 3, generator=gen(1)).requires_grad_(True)
    d = scene.signed_distance(p)
    gradient = torch.autograd.grad(d.sum(), p)[0].norm(dim=1)
    outside = d.detach() > 0.02
    assert gradient[outside].sub(1).abs().max() < 1e-3                                   # a true distance has unit slope
    assert 0.02 < float((d < 0).float().mean()) < 0.2                                    # the shapes fill a modest part of the cube


def test_density_and_colour_follow_the_shapes():
    density, colour = scene.density_and_colour(torch.tensor([[0.5, 0.5, 0.60], [0.05, 0.05, 0.95], [0.76, 0.5, 0.42]]))
    assert density[0] > 0.99 * scene.DENSITY_SCALE and density[1] < 1e-3
    assert colour[0].tolist() == pytest.approx(scene.SHAPES[1][1], abs=1e-3) and colour[2].tolist() == pytest.approx(scene.SHAPES[0][1], abs=1e-3)
    assert ((colour >= 0) & (colour <= 1)).all()


def test_camera_rays_and_box_intersection():
    origins, directions = scene.camera_rays(30.0, 20.0, 8)
    assert origins.shape == directions.shape == (64, 3)
    assert directions.norm(dim=1).sub(1).abs().max() < 1e-5
    assert (origins - torch.tensor([0.5, 0.5, 0.5])).norm(dim=1) == pytest.approx([1.25] * 64, abs=1e-5)
    centre_ray = directions.reshape(8, 8, 3)[3:5, 3:5].mean(dim=(0, 1))
    towards = torch.nn.functional.normalize(torch.tensor([0.5, 0.5, 0.5]) - origins[0], dim=0)
    assert torch.dot(torch.nn.functional.normalize(centre_ray, dim=0), towards) > 0.999
    assert directions.reshape(8, 8, 3)[0, :, 2].mean() > directions.reshape(8, 8, 3)[-1, :, 2].mean()     # top row looks up
    near, far = ray_box(torch.tensor([[-1.0, 0.5, 0.5], [-1.0, 0.5, 0.5], [0.5, 0.5, 0.5]]),
                        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    assert (near[0], far[0]) == (pytest.approx(1.0), pytest.approx(2.0)) and far[1] <= near[1]
    assert (near[2], far[2]) == (0.0, pytest.approx(0.5))                                # starting inside the cube
    cams = scene.ring_of_cameras(6)
    assert [c[0] for c in cams] == [0, 60, 120, 180, 240, 300] and {c[1] for c in cams} == {15.0, 40.0}


def test_volume_rendering_limits():
    origins, directions = scene.camera_rays(0.0, 0.0, 6)
    empty = lambda p: (torch.zeros(len(p)), torch.zeros(len(p), 3))                                   # noqa: E731
    solid = lambda p: (torch.full((len(p),), 1e4), torch.tensor([0.2, 0.4, 0.6]).expand(len(p), 3))   # noqa: E731
    assert torch.allclose(render_rays(empty, origins, directions), torch.ones(36, 3))                 # background only
    assert torch.allclose(render_rays(solid, origins, directions), torch.tensor([0.2, 0.4, 0.6]).expand(36, 3), atol=1e-4)
    miss = render_rays(solid, torch.tensor([[-1.0, 0.5, 0.5]]), torch.tensor([[0.0, 1.0, 0.0]]))
    assert torch.allclose(miss, torch.ones(1, 3))
    half = lambda p: (torch.full((len(p),), math.log(2.0)), torch.zeros(len(p), 3))                   # noqa: E731
    through = render_rays(half, torch.tensor([[-1.0, 0.5, 0.5]]), torch.tensor([[1.0, 0.0, 0.0]]), samples=64)
    assert through == pytest.approx(0.5, abs=1e-4)                          # unit path, density ln 2: half the light gets through
    jittered = render_rays(solid, origins, directions, generator=gen(0))
    assert torch.allclose(jittered, render_rays(solid, origins, directions), atol=1e-4)


def test_reference_image_shows_the_scene_on_a_white_background():
    image = render_image(scene.density_and_colour, 20.0, 25.0, 24, samples=64)
    assert image.shape == (24, 24, 3) and image.min() >= 0 and image.max() <= 1
    assert torch.allclose(image[0, 0], torch.ones(3)) and (image[12, 12] < 0.95).any()
    assert 0.1 < float((image.mean(dim=2) < 0.98).float().mean()) < 0.8


def test_image_task_coordinates_and_scoring():
    task = ImageTask(TaskConfig("image", "flower"))
    assert load_photo("flower").shape == (427, 640, 3) and task.coords.shape == (427 * 640, 2)
    assert task.coords.min() > 0 and task.coords.max() < 1
    assert task.coords[0].tolist() == pytest.approx([0.5 / 640, 0.5 / 427]) and task.coords[640].tolist() == pytest.approx([0.5 / 640, 1.5 / 427])
    field = Field(2, 3, EncodingConfig("identity"), FieldConfig(hidden=8))
    loss = task.loss(field, 256, gen(0))
    assert loss.requires_grad and task.predict(field).shape == (427, 640, 3) and 3 < task.evaluate(field)["psnr"] < 20
    oracle = lambda xy: task.photo[(xy[:, 1] * 427).long(), (xy[:, 0] * 640).long()]                  # noqa: E731
    assert task.evaluate(oracle)["psnr"] == float("inf")
    for bad in (dict(kind="video"), dict(kind="image", name="cat")):
        with pytest.raises(ValueError):
            TaskConfig(**bad)


def test_sdf_task_samples_near_the_surface_and_scores_the_truth_perfectly():
    task = SdfTask(TaskConfig("sdf"), grid=24)
    points = task.sample(2000, gen(0))
    assert points.shape == (2000, 3) and points.min() >= 0 and points.max() <= 1
    near, uniform = scene.signed_distance(points[:1000]).abs(), scene.signed_distance(points[1000:]).abs()
    assert near.median() < 0.02 < uniform.median()
    truth = lambda p: scene.signed_distance(p)[:, None]                                               # noqa: E731
    assert task.evaluate(truth) == {"iou": 1.0, "surface_error": 0.0}
    empty = task.evaluate(lambda p: torch.ones(len(p), 1))
    assert empty["iou"] == 0.0 and empty["surface_error"] > 0.5
    truncated = lambda p: scene.signed_distance(p).clamp(-0.1, 0.1)[:, None]                         # noqa: E731
    assert float(task.loss(truncated, 512, gen(1))) == 0.0 < float(task.loss(truth, 512, gen(1)))    # far distances are not learned


def test_nerf_task_views_and_wrapper():
    task = build_task(TaskConfig("nerf", views=4, view_size=12, samples=16))
    assert isinstance(task, NerfTask) and task.origins.shape == task.directions.shape == task.colours.shape == (4 * 144, 3)
    assert len(task.test_images) == 6 and task.test_images[0].shape == (12, 12, 3)
    assert not set(task.test_cameras) & set(task.train_cameras)
    field = Field(3, 4, EncodingConfig(levels=4, base_res=4, max_res=32, log2_table=10), FieldConfig(hidden=16))
    density, colour = radiance_from(field)(torch.rand(10, 3))
    assert density.shape == (10,) and (density > 0).all() and colour.shape == (10, 3) and ((colour > 0) & (colour < 1)).all()
    assert task.loss(field, 64, gen(0)).requires_grad and task.predict(field).shape == (12, 12, 3)
    exact = lambda p: scene.density_and_colour(p)                                                     # noqa: E731
    reference = render_image(exact, *task.test_cameras[0], 12, samples=64)
    assert psnr(render_image(exact, *task.test_cameras[0], 12, samples=16), reference) > 22          # fewer samples: close, not equal
