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
def dataset(tmp_path_factory):
    pytest.importorskip("bpy")
    from real2proc.synth.objects.datagen import build_index, generate_samples

    out = tmp_path_factory.mktemp("objects")
    for name in NAMES:
        res = generate_samples(name, 3, 7, out, "train", CFG)
        assert res["done"] == ["7_000", "7_001", "7_002"] and res["failed"] == {}
    assert generate_samples("drawer", 1, 8, out, "test", CFG)["done"] == ["8_000"]
    return out, build_index(out)


@pytest.mark.parametrize("name", NAMES)
def test_sample_contents(dataset, name):
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS
    from real2proc.synth.objects.datagen import read_sample

    enc = ParamEncoding(SCHEMAS[name])
    V, R = CFG.n_views, CFG.resolution
    seeds = set()
    for i in range(3):
        s = read_sample(dataset[0] / name / f"7_00{i}")
        assert s["generator"] == name and s["split"] == "train" and s["index"] == i
        seeds.add(s["seed"])
        assert s["x"].shape == s["x_mask"].shape == (enc.dim,)
        assert s["rgba"].shape == (V, R, R, 4) and s["rgba"].dtype == np.uint8
        assert s["depth"].shape == s["mask"].shape == (V, R, R)
        assert s["K"].shape == (V, 3, 3) and s["c2w"].shape == (V, 4, 4)

        SCHEMAS[name].validate(s["params"])  # JSON round trip keeps params valid
        x, m = enc.encode(s["params"])  # x is the encoding of the stored params
        np.testing.assert_array_equal(s["x"], x)
        np.testing.assert_array_equal(s["x_mask"], m)

        lo, hi = s["bbox"]
        for v in range(V):
            mask, alpha = s["mask"][v], s["rgba"][v, ..., 3] > 127
            assert mask.mean() > 0.02  # the object is in view
            # every opaque pixel has depth (glass may be see-through in alpha but has depth)
            assert (alpha & ~mask).sum() <= 0.01 * alpha.sum()
            # depth is along the camera axis: back-projected pixels lie on the object
            ys, xs = np.nonzero(mask)
            z = s["depth"][v][ys, xs].astype(np.float64)
            K, c2w = s["K"][v], s["c2w"][v]
            pc = np.stack(
                [(xs + 0.5 - K[0, 2]) / K[0, 0] * z, (ys + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1
            )
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
            outside = np.maximum(lo - pw, 0) + np.maximum(pw - hi, 0)
            assert np.percentile(np.linalg.norm(outside, axis=1), 99) < 0.02
    assert len(seeds) == 3


def test_params_rebuild_the_rendered_asset(dataset):
    from real2proc.procgen.build import build_asset, face_vertices
    from real2proc.synth.objects.datagen import read_sample
    from tests.test_procgen import _delete

    s = read_sample(dataset[0] / "drawer" / "7_000")
    obj = build_asset("drawer", s["params"], seed=int(s["seed"]))
    co, _ = face_vertices(obj)
    _delete(obj)
    np.testing.assert_allclose([co.min(0), co.max(0)], s["bbox"], atol=1e-5)


def test_index_in_dipcg_layout(dataset):
    from real2proc.procgen.schema import SCHEMAS
    from real2proc.synth.objects.datagen import build_index

    out, index = dataset
    gens = {g["name"]: g for g in index["generators"]}
    assert set(gens) == set(SCHEMAS)  # every generator has an id, data or not
    assert [g["id"] for g in index["generators"]] == list(range(len(SCHEMAS)))
    offsets = [g["offset"] for g in index["generators"]]
    assert offsets == list(np.cumsum([0] + [g["dim"] for g in index["generators"]])[:-1])
    assert (gens["cabinet"]["train"], gens["cabinet"]["test"]) == (3, 0)
    assert (gens["drawer"]["train"], gens["drawer"]["test"]) == (3, 1)

    train = (out / "drawer" / "train_list_mv.txt").read_text().split()
    test = (out / "drawer" / "test_list_mv.txt").read_text().split()
    assert len(train) == 3 * CFG.n_views and test == ["8_000/8_000_00.png", "8_000/8_000_01.png"]
    for line in train + test:  # DI-PCG's ImageParamsDataset: id = line.split("/")[0]
        assert (out / "drawer" / line).exists()
        assert (out / "drawer" / line.split("/")[0] / "params.txt").exists()
    params_dict = json.loads((out / "drawer" / "params_dict.txt").read_text())
    assert params_dict["dim"] == gens["drawer"]["dim"]
    assert not list(out.glob("*/.*.tmp"))

    # ids are kept when the index is rebuilt, also if generators.json lists another order
    data = json.loads((out / "generators.json").read_text())
    data["generators"].reverse()
    (out / "generators.json").write_text(json.dumps(data))
    again = build_index(out)
    assert [g["name"] for g in again["generators"]] == [g["name"] for g in data["generators"]]


def test_seed_is_used_once(dataset):
    from real2proc.synth.objects.datagen import generate_samples

    with pytest.raises(FileExistsError):
        generate_samples("drawer", 1, 7, dataset[0], "test", CFG)


def test_stale_encoding_is_rejected(dataset, tmp_path):
    import shutil

    from real2proc.synth.objects.datagen import read_sample

    d = tmp_path / "7_000"
    shutil.copytree(dataset[0] / "drawer" / "7_000", d)
    meta = json.loads((d / "sample.json").read_text())
    (d / "sample.json").write_text(json.dumps({**meta, "encoding": "0" * 16}))
    with pytest.raises(ValueError, match="re-encode"):
        read_sample(d)
    read_sample(d, check_encoding=False)
