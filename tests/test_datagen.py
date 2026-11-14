"""Training data generator (synth.objects.datagen). Camera tests need no Blender;
render tests need bpy + Infinigen and an NVIDIA GPU for Cycles (real2proc env)."""

import json

import numpy as np
import pytest

from real2proc.synth.objects.datagen import (
    RenderConfig,
    look_at,
    sample_cameras,
    sample_seed,
)


def _project(view, points):
    w2c = np.linalg.inv(view["c2w"])
    pc = points @ w2c[:3, :3].T + w2c[:3, 3]
    uv = pc @ view["K"].T
    return uv[:, :2] / uv[:, 2:], pc[:, 2]


def test_look_at():
    eye, target = np.array([3.0, 1.0, 2.0]), np.array([0.0, 0.5, 0.4])
    m = look_at(eye, target, roll=0.3)
    np.testing.assert_allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-12)
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0)
    fwd = (target - eye) / np.linalg.norm(target - eye)
    np.testing.assert_allclose(-m[:3, 2], fwd, atol=1e-12)  # Blender cameras look down -Z
    np.testing.assert_allclose(m[:3, 3], eye)
    assert look_at(eye, target)[2, 1] > 0  # unrolled: camera up points up


def test_sample_cameras_frame_the_object():
    cfg = RenderConfig(target_jitter=0.0, roll_deg=0.0)
    center, radius = np.array([0.3, -0.2, 0.8]), 0.9
    views = sample_cameras(center, radius, cfg, np.random.default_rng(0))
    assert len(views) == cfg.n_views == 24
    az = sorted(v["azimuth_deg"] for v in views)  # stratified over the range
    edges = np.linspace(*cfg.azimuth_deg, cfg.n_views + 1)
    assert all(lo <= a <= hi for a, lo, hi in zip(az, edges[:-1], edges[1:]))
    # points on the bounding sphere project inside the image, the center to its middle
    sphere = center + radius * np.random.default_rng(1).normal(size=(500, 3))
    sphere = center + radius * (sphere - center) / np.linalg.norm(sphere - center, axis=1)[:, None]
    for v in views:
        uv, z = _project(v, center[None])
        np.testing.assert_allclose(uv[0], [cfg.resolution / 2] * 2, atol=1e-6)
        assert z[0] == pytest.approx(v["distance"])
        uv, z = _project(v, sphere)
        assert (z > 0).all() and (uv >= 0).all() and (uv <= cfg.resolution).all()


def test_sample_seed():
    assert sample_seed("drawer", 3) == sample_seed("drawer", 3)
    seeds = {
        sample_seed(n, i, b, a)
        for n in ("drawer", "door")
        for i in range(50)
        for b in (0, 1)
        for a in (0, 1)
    }
    assert len(seeds) == 400 and all(0 <= s < 2**31 for s in seeds)


# ---------------------------------------------------------------- with Blender

CFG = RenderConfig(resolution=128, n_views=2, samples=8)
NAMES = ("cabinet", "drawer")  # cabinet: geometry nodes read hidden helper objects


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    pytest.importorskip("bpy")
    from real2proc.synth.objects.datagen import generate_shard

    out = tmp_path_factory.mktemp("objects")
    paths = {}
    for name in NAMES:
        res = generate_shard(name, 3, 7, out, CFG)
        assert res["done"] == [0, 1, 2] and res["failed"] == {}
        assert res["path"].name == "shard_7.npz"
        paths[name] = res["path"]
    return out, paths


@pytest.mark.parametrize("name", NAMES)
def test_shard_contents(shards, name):
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS
    from real2proc.synth.objects.datagen import read_shard

    s = read_shard(shards[1][name])
    enc = ParamEncoding(SCHEMAS[name])
    n, V, R = 3, CFG.n_views, CFG.resolution
    assert s["meta"]["generator"] == name and s["meta"]["dim"] == enc.dim
    assert s["meta"]["seed"] == 7
    assert s["x"].shape == s["x_mask"].shape == (n, enc.dim) and s["x"].dtype == np.float32
    assert s["rgba"].shape == (n, V, R, R, 4) and s["rgba"].dtype == np.uint8
    assert s["depth"].shape == s["mask"].shape == (n, V, R, R)
    assert s["K"].shape == (n, V, 3, 3) and s["c2w"].shape == (n, V, 4, 4)
    assert list(s["index"]) == [0, 1, 2] and len(set(s["seed"])) == n

    for j in range(n):
        SCHEMAS[name].validate(s["params"][j])  # JSON round trip keeps params valid
        x, m = enc.encode(s["params"][j])  # x is the encoding of the stored params
        np.testing.assert_array_equal(s["x"][j], x)
        np.testing.assert_array_equal(s["x_mask"][j], m)

        lo, hi = s["bbox"][j]
        for v in range(V):
            mask, alpha = s["mask"][j, v], s["rgba"][j, v, ..., 3] > 127
            assert mask.mean() > 0.02  # the object is in view
            # every opaque pixel has depth (glass may be see-through in alpha but has depth)
            assert (alpha & ~mask).sum() <= 0.01 * alpha.sum()
            # depth is along the camera axis: back-projected pixels lie on the object
            ys, xs = np.nonzero(mask)
            z = s["depth"][j, v][ys, xs].astype(np.float64)
            K, c2w = s["K"][j, v], s["c2w"][j, v]
            pc = np.stack(
                [(xs + 0.5 - K[0, 2]) / K[0, 0] * z, (ys + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1
            )
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
            outside = np.maximum(lo - pw, 0) + np.maximum(pw - hi, 0)
            assert np.percentile(np.linalg.norm(outside, axis=1), 99) < 0.02


def test_params_rebuild_the_rendered_asset(shards):
    from real2proc.procgen.build import build_asset, face_vertices
    from real2proc.synth.objects.datagen import read_shard
    from tests.test_procgen import _delete

    s = read_shard(shards[1]["drawer"])
    obj = build_asset("drawer", s["params"][0], seed=int(s["seed"][0]))
    co, _ = face_vertices(obj)
    _delete(obj)
    np.testing.assert_allclose([co.min(0), co.max(0)], s["bbox"][0], atol=1e-5)


def test_shard_seeds(shards):
    from real2proc.synth.objects.datagen import generate_shard, read_shard

    out, paths = shards
    assert not list(out.glob("*/*.tmp*"))
    with pytest.raises(FileExistsError):  # a seed is used once
        generate_shard("drawer", 3, 7, out, CFG)
    other = read_shard(generate_shard("drawer", 1, 8, out, CFG)["path"])
    assert other["seed"][0] not in read_shard(paths["drawer"])["seed"]


def test_stale_encoding_is_rejected(shards, tmp_path):
    from real2proc.synth.objects.datagen import read_shard

    with np.load(shards[1]["drawer"]) as z:
        data = dict(z)
    meta = json.loads(str(data["meta"]))
    data["meta"] = np.array(json.dumps({**meta, "encoding": "0" * 16}))
    np.savez(tmp_path / "stale.npz", **data)
    with pytest.raises(ValueError, match="re-encode"):
        read_shard(tmp_path / "stale.npz")
    read_shard(tmp_path / "stale.npz", check_encoding=False)
