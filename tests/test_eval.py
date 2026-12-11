import numpy as np
import pytest

from real2proc.eval.shape import (
    chamfer,
    emd,
    f_score,
    normalize,
    param_mae,
    sample_surface,
    shape_metrics,
)
from real2proc.inverse.data.objects import split_held_out


def _cube(size=1.0):
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return v, np.array(tris)


def test_sample_surface_lies_on_the_mesh_and_covers_it():
    v, t = _cube()
    p = sample_surface(v, t, 6000, np.random.default_rng(0))
    on_face = np.isclose(p, 0, atol=1e-9) | np.isclose(p, 1, atol=1e-9)
    assert on_face.any(axis=1).all()  # every point on some face
    for axis in range(3):  # each of the 6 faces gets about 1/6
        assert abs(np.isclose(p[:, axis], 0).mean() - 1 / 6) < 0.03


def test_identical_shapes_score_perfectly():
    rng = np.random.default_rng(0)
    v, t = _cube()
    a = sample_surface(v, t, 4000, rng)
    res = shape_metrics(a, a.copy(), rng, emd_points=500)
    for mode in ("shape", "size"):
        assert res[mode]["cd"] == pytest.approx(0, abs=1e-12)
        # two random 500-point subsets of the same surface: points ~0.1 apart
        assert res[mode]["emd"] < 0.12
        assert res[mode]["f@0.05"] == 1.0


def test_metrics_on_a_known_offset():
    a = np.zeros((10, 3))
    b = a + [0.3, 0, 0]
    assert chamfer(a, b) == pytest.approx(0.3)
    assert emd(a, b) == pytest.approx(0.3)
    assert f_score(a, b, 0.5) == 1.0 and f_score(a, b, 0.1) == 0.0


def test_emd_finds_the_one_to_one_matching():
    a = np.array([[0.0, 0, 0], [1, 0, 0]])
    b = np.array([[1.0, 0, 0], [0, 0, 0]])  # same points, other order
    assert emd(a, b) == 0
    with pytest.raises(ValueError, match="equal"):
        emd(a, b[:1])


def test_shape_normalization_ignores_size_and_size_normalization_does_not():
    rng = np.random.default_rng(0)
    v, t = _cube()
    gt = sample_surface(v, t, 3000, rng)
    big = sample_surface(v * 2 + 5, t, 3000, rng)  # same shape, twice the size, moved
    p, _ = normalize(big, gt, "shape")
    assert np.allclose(p.min(0), -0.5) and np.allclose(p.max(0), 0.5)
    res = shape_metrics(big, gt, rng, emd_points=300)
    assert res["shape"]["cd"] < 0.04  # sampling noise: 3000 points, ~0.045 apart
    assert res["size"]["cd"] > 0.2  # a cube twice as big is wrong in size
    with pytest.raises(ValueError, match="mode"):
        normalize(big, gt, "scale")


def test_param_mae_ignores_masked_slots():
    assert param_mae([1, 5], [0, 0], [1, 0]) == 1.0


def test_held_out_split_is_two_fixed_halves():
    ids = [f"{s}_{i:03d}" for s in (11, 22) for i in range(15)]
    parts = split_held_out(ids)
    assert len(parts["val"]) == len(parts["test"]) == 15
    assert set(parts["val"]) | set(parts["test"]) == set(ids)
    assert split_held_out(reversed(ids)) == parts  # order of the input does not matter
    more = split_held_out(ids + ["33_000"])  # one new object: nobody else changes side
    assert len(set(parts["val"]) - set(more["val"])) <= 1
