"""Scale and gravity on a synthetic box room with known scale and gravity.

The room is rendered by ray casting into depth maps, then expressed the way VGGT
would give it: world = first camera, units = metres / SCALE.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from real2proc.geometry import metric_depth
from real2proc.geometry.planes import extract_planes, fit_plane
from real2proc.geometry.scale import (
    Config,
    Cue,
    Prior,
    camera_up,
    combine,
    disagreement,
    estimate,
    estimate_gravity,
    parse_known,
    upright_transform,
)
from real2proc.geometry.unproject import load_ply, save_ply
from real2proc.io.geometry import Geometry
from real2proc.io.instances import Instances, KeyframeView, ObjectInstance

ROOM = (4.0, 5.0, 2.5)  # x, y, z extent in metres, centred on x, y; floor at z = 0
SCALE = 1.6  # metres per model unit
CAM_HEIGHT = 1.4
H = W = 48
F = 30.0
DOOR = {"y": (-0.45, 0.45), "z": (0.0, 2.03)}  # on the wall x = +2


def _camera(pos, yaw, pitch):
    """World-to-camera R (OpenCV axes) for a camera at pos looking along yaw, pitched
    down by pitch (radians), world z up."""
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f]), np.asarray(pos, float)


def _render(R, c, drop=()):
    """z-depth of the room box from one camera; surfaces in `drop` (floor, ceiling)
    are left empty (depth 0)."""
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rays_cam = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u, float)], -1)
    rays = rays_cam @ R  # world directions (R^T @ ray)
    hx, hy, hz = ROOM[0] / 2, ROOM[1] / 2, ROOM[2]
    best = np.full((H, W), np.inf)
    label = np.full((H, W), "", dtype=object)
    for axis, value, name in [
        (0, hx, "wall"), (0, -hx, "wall"), (1, hy, "wall"), (1, -hy, "wall"),
        (2, 0.0, "floor"), (2, hz, "ceiling"),
    ]:  # fmt: skip
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (value - c[axis]) / rays[..., axis]
        hit = (t > 0) & (t < best)
        best = np.where(hit, t, best)
        label = np.where(hit, name, label)
    depth = best  # rays have z = 1 in camera frame, so t is z-depth
    for name in drop:
        depth = np.where(label == name, 0.0, depth)
    return depth


def _scene(drop=(), n=10, seed=0, noise=0.003):
    """Geometry in model units with world = first camera, and the true up in it."""
    rng = np.random.default_rng(seed)
    Rs, cs, depths = [], [], []
    for i in range(n):
        yaw = 2 * np.pi * i / n + rng.normal(0, 0.1)
        pitch = np.radians(rng.uniform(5, 25))
        pos = [rng.uniform(-0.5, 0.5), rng.uniform(-0.8, 0.8), CAM_HEIGHT + rng.normal(0, 0.03)]
        R, c = _camera(pos, yaw, pitch)
        d = _render(R, c, drop)
        d = np.where(d > 0, d + rng.normal(0, noise, d.shape), 0.0)
        Rs.append(R), cs.append(c), depths.append(d)
    R0, c0 = Rs[0], cs[0]
    ext = []
    for R, c in zip(Rs, cs):
        # x_cam = R (x - c); x = R0^T y + c0 (y in camera-0 frame)
        Rm = R @ R0.T
        tm = R @ (c0 - c)
        ext.append(np.hstack([Rm, tm[:, None] / SCALE]))
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    geom = Geometry(
        frame_ids=np.arange(n) * 5,
        image_size=(H, W),
        intrinsics=np.stack([K] * n),
        extrinsics=np.stack(ext),
        depth=np.stack(depths) / SCALE,
        depth_conf=np.ones((n, H, W)),
    )
    to_model = lambda p: (np.asarray(p) - c0) @ R0.T / SCALE
    return geom, R0 @ np.array([0, 0, 1.0]), to_model


def _door_scene(tmp_path, geom, to_model, z=DOOR["z"], box=(10, 5, 30, 40)):
    """A stage B door on the wall x = +2: points/0.ply and instances.json."""
    rng = np.random.default_rng(1)
    pts = np.stack(
        [
            np.full(3000, ROOM[0] / 2 - 0.01),
            rng.uniform(*DOOR["y"], 3000),
            rng.uniform(*z, 3000),
        ],
        1,
    )
    save_ply(tmp_path / "points/0.ply", to_model(pts).astype(np.float32))
    obj = ObjectInstance(
        id=0,
        generator="door",
        confidence=1.0,
        votes={"door": 1.0},
        prompts=["door"],
        num_frames=20,
        max_score=0.9,
        keyframes=[KeyframeView(int(geom.frame_ids[0]), 0.9, list(box), 0.2)],
        points="points/0.ply",
        num_points=3000,
    )
    n = geom.num_frames
    inst = Instances(geom.frame_ids, (H, W), (H, W), [obj], np.zeros((1, n, H, W), bool))
    inst.save(tmp_path)
    geom.save(tmp_path / "geometry.npz")
    return inst


def _cfg_dict(**kw):
    import yaml

    d = yaml.safe_load((Path(__file__).parents[1] / "configs/scale.yaml").read_text())
    d.update(kw)
    return d


def _cfg(**kw):
    return Config.from_dict(_cfg_dict(**kw))


def _deg(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


# --- planes -----------------------------------------------------------------------------


def test_fit_and_extract_planes():
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(-2, 2, (2000, 2)), rng.normal(0, 0.005, 2000)]
    wall = np.c_[rng.normal(1.5, 0.005, 1000), rng.uniform(-2, 2, (1000, 2))]
    clutter = rng.uniform(-2, 2, (300, 3))
    planes = extract_planes(np.r_[floor, wall, clutter], threshold=0.02, min_inliers=500)
    assert len(planes) == 2
    assert abs(abs(planes[0].normal[2]) - 1) < 1e-3 and planes[0].num_inliers >= 2000
    assert abs(abs(planes[1].normal[0]) - 1) < 1e-3
    assert abs(abs(planes[1].offset) - 1.5) < 0.01
    p = fit_plane(floor)
    assert np.abs(p.distance(floor)).max() < 0.03


# --- gravity ----------------------------------------------------------------------------


def test_camera_up_is_rough_up():
    geom, up, _ = _scene()
    assert _deg(camera_up(geom), up) < 25  # cameras pitched 5-25 degrees down


def test_gravity_from_floor():
    geom, up, _ = _scene()
    res = estimate(geom, _cfg())
    assert res.gravity.source == "floor" and _deg(res.gravity.up, up) < 1.0
    assert res.gravity.ceiling is not None


def test_gravity_from_walls():
    geom, up, _ = _scene(drop=("floor", "ceiling"))
    res = estimate(geom, _cfg(), manual_scale=1.0)
    assert res.gravity.source == "walls" and res.gravity.floor is None
    assert _deg(res.gravity.up, up) < 1.0


def test_gravity_from_cameras():
    geom, _up, _ = _scene()
    blob = np.random.default_rng(0).normal(0, 1, (5000, 3))  # no planes
    g = estimate_gravity(geom, blob, 1.0, _cfg())
    assert g.source == "camera" and np.allclose(g.up, camera_up(geom))


# --- scale ------------------------------------------------------------------------------


def test_scale_from_door(tmp_path):
    geom, _up, to_model = _scene()
    inst = _door_scene(tmp_path, geom, to_model)
    res = estimate(geom, _cfg(), tmp_path, inst)
    # no assumed camera or ceiling height: the door is the only guess
    assert [c.name for c in res.cues] == ["object 0 (door)"]
    door = res.cues[0]
    assert door.used and door.kind == "prior" and abs(door.scale - SCALE) / SCALE < 0.03
    assert res.source == "estimate" and abs(res.scale - SCALE) / SCALE < 0.03
    assert res.gravity.wall_tilt < 1.0 and res.warnings(5.0, 0.15) == []


def test_no_cue_no_scale():
    geom, _, _ = _scene()
    res = estimate(geom, _cfg())
    assert res.cues == [] and res.scale is None and res.source == "none"


def test_frame_ratios():
    geom, _, _ = _scene()
    rng = np.random.default_rng(0)
    metric = geom.depth * SCALE * (1 + rng.normal(0, 0.05, geom.depth.shape))
    metric[3] *= 3.0  # one keyframe badly off: the median over keyframes ignores it
    cfg = metric_depth.Config(min_pixels=100)
    r = metric_depth.frame_ratios(geom.depth, geom.depth_conf, metric, cfg)
    assert np.all(np.abs(np.delete(r, 3) / SCALE - 1) < 0.02) and r[3] > 2 * SCALE
    assert abs(np.median(r) / SCALE - 1) < 0.02
    # too few pixels in range: no guess
    far = np.where(np.arange(len(metric))[:, None, None] == 0, 50.0, metric)
    assert np.isnan(metric_depth.frame_ratios(geom.depth, geom.depth_conf, far, cfg)[0])


def test_metric_depth_beats_priors_and_measured_beats_both(tmp_path):
    geom, _, to_model = _scene()
    inst = _door_scene(tmp_path, geom, to_model)
    rng = np.random.default_rng(0)
    ratios = SCALE * 1.1 * (1 + rng.normal(0, 0.03, geom.num_frames))  # 10% too large
    ratios[2] = np.nan
    res = estimate(geom, _cfg(), tmp_path, inst, metric_ratios=ratios)
    cue = next(c for c in res.cues if c.name == "metric_depth")
    assert cue.kind == "learned" and cue.detail["frames"] == geom.num_frames - 1
    assert abs(res.scale / (SCALE * 1.1) - 1) < 0.03  # not the door's
    res = estimate(geom, _cfg(), tmp_path, inst, metric_ratios=ratios, camera_height=1.6)
    assert abs(res.scale / (SCALE * 1.6 / CAM_HEIGHT) - 1) < 0.05  # the measured height
    none = estimate(geom, _cfg(), metric_ratios=np.full(5, np.nan))
    assert none.scale is None and not none.cues[0].used


def test_cut_off_door_is_skipped(tmp_path):
    geom, _, to_model = _scene()
    inst = _door_scene(tmp_path, geom, to_model, z=(0.8, 2.03))  # bottom hidden
    res = estimate(geom, _cfg(), tmp_path, inst)
    door = next(c for c in res.cues if c.name.startswith("object"))
    assert not door.used and "floor" in door.note
    inst = _door_scene(tmp_path, geom, to_model, box=(10, 0, 30, 40))  # top at the edge
    door = next(
        c for c in estimate(geom, _cfg(), tmp_path, inst).cues if c.name.startswith("object")
    )
    assert not door.used and "top" in door.note


def test_scale_without_floor_uses_door_height(tmp_path):
    geom, _, to_model = _scene(drop=("floor", "ceiling"))
    inst = _door_scene(tmp_path, geom, to_model)
    res = estimate(geom, _cfg(), tmp_path, inst)
    assert [c.name for c in res.cues if c.used] == ["object 0 (door)"]
    assert abs(res.scale - SCALE) / SCALE < 0.03


def test_known_height_wins(tmp_path):
    geom, _, to_model = _scene()
    inst = _door_scene(tmp_path, geom, to_model)
    # claim the door is 2.4 m: the scale follows the measurement, not the priors
    res = estimate(geom, _cfg(), tmp_path, inst, known={"0": 2.4})
    assert abs(res.scale - SCALE * 2.4 / 2.03) / SCALE < 0.03
    with pytest.raises(ValueError, match="no such object"):
        estimate(geom, _cfg(), tmp_path, inst, known={"fridge": 1.8})


def test_camera_height_given():
    geom, _, _ = _scene()
    res = estimate(geom, _cfg(), camera_height=1.6)
    (cam,) = res.cues
    assert cam.name == "camera_height" and cam.kind == "measured" and cam.size == 1.6
    assert abs(cam.measured * SCALE - CAM_HEIGHT) < 0.05
    assert abs(res.scale - SCALE * 1.6 / CAM_HEIGHT) / SCALE < 0.05


def test_combine_ignores_one_bad_cue():
    cues = [
        Cue("a", 1.0, 2.0, 0.05),
        Cue("b", 1.02, 2.0, 0.05),
        Cue("c", 0.5, 2.0, 0.05),  # off by 2x
        Cue("d", 0.1, 2.0, 0.05, used=False),
    ]
    scale = combine(cues)
    assert scale in (2.0, 2.0 / 1.02)
    assert abs(disagreement(cues, scale) - np.log(2 * scale / 2.0)) < 0.03  # the bad cue
    assert combine([Cue("x", None, 1.0, 0.1, used=False)]) is None
    # the best kind decides, however many priors disagree
    kinds = cues + [Cue("m", 1.0, 3.0, 1.0, kind="learned")]
    assert combine(kinds) == 3.0
    assert combine(kinds + [Cue("k", 1.0, 5.0, 1.0, kind="measured")]) == 5.0


def test_parse_known():
    assert parse_known(["door=2.1", " 4 =0.9"]) == {"door": 2.1, "4": 0.9}
    for bad in (["door"], ["door=-1"]):
        with pytest.raises(ValueError):
            parse_known(bad)


def test_config_objects():
    cfg = _cfg()
    assert isinstance(cfg.objects["door"], Prior) and cfg.objects["door"].on_floor
    from real2proc.procgen.schema import SCHEMAS

    assert set(cfg.objects) <= set(SCHEMAS)


# --- output -----------------------------------------------------------------------------


def test_upright_transform():
    geom, _up, to_model = _scene()
    res = estimate(geom, _cfg())
    T = upright_transform(res.gravity.up, res.gravity.floor_height, SCALE)
    corners = to_model([[1.0, 2.0, 0.0], [-1.5, 0.3, 0.0], [0.2, -1.0, 2.5]])
    out = corners @ T[:3, :3].T + T[:3, 3]
    assert np.allclose(out[:, 2], [0.0, 0.0, 2.5], atol=0.03)
    # distances are in metres
    assert abs(np.linalg.norm(out[0] - out[1]) - np.hypot(2.5, 1.7)) < 0.03


def test_run_scale_script(tmp_path):
    import yaml

    geom, up, to_model = _scene()
    _door_scene(tmp_path, geom, to_model)
    cfg = _cfg_dict()
    cfg["metric_depth"]["enabled"] = False  # no GPU model in the tests
    (tmp_path / "scale.yaml").write_text(yaml.safe_dump(cfg))
    script = Path(__file__).parents[1] / "scripts/run_scale.py"
    cmd = [sys.executable, str(script), str(tmp_path), "--config", str(tmp_path / "scale.yaml")]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    g = Geometry.load(tmp_path / "geometry.npz")
    assert abs(g.scale - SCALE) / SCALE < 0.03 and _deg(g.gravity, up) < 1.0
    np.testing.assert_array_equal(g.depth, geom.depth)  # depth stays in model units
    info = json.loads((tmp_path / "scale.json").read_text())
    assert info["gravity_source"] == "floor" and info["scale_source"] == "estimate"
    # rerun is skipped without --force
    again = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert "skipping" in again.stdout


def test_load_ply_roundtrip(tmp_path):
    pts = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
    cols = np.arange(30, dtype=np.uint8).reshape(10, 3)
    save_ply(tmp_path / "a.ply", pts, cols)
    p, c = load_ply(tmp_path / "a.ply")
    np.testing.assert_array_equal(p, pts)
    np.testing.assert_array_equal(c, cols)
    save_ply(tmp_path / "b.ply", pts)
    assert load_ply(tmp_path / "b.ply")[1] is None


def test_warnings(tmp_path):
    geom, _, to_model = _scene()
    inst = _door_scene(tmp_path, geom, to_model)
    res = estimate(geom, _cfg(), tmp_path, inst, camera_height=2.2)  # a wrong height
    (w,) = res.warnings(5.0, 0.15)
    assert "door" in w and "disagree" in w
    up = res.gravity.up
    side = np.cross(up, [1.0, 0, 0])
    tilted = up + np.tan(np.radians(10)) * side / np.linalg.norm(side)
    res.gravity.up = tilted / np.linalg.norm(tilted)  # gravity off by 10 degrees: walls lean
    assert any("lean" in w for w in res.warnings(5.0, 0.15))
