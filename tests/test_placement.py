"""Stage D: upright boxes, URDF meshes at rest, ICP of an asset onto partial, noisy
points with a known pose, placements.json, and run_placement.py on a hand-made scene.
numpy / scipy / trimesh only (no Blender)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from real2proc.io.placements import Placement, Placements
from real2proc.placement import icp
from real2proc.placement.obb import fit_box, remove_outliers


def _yaw_diff(a, b, period=np.pi / 2):
    d = (a - b) % period
    return min(d, period - d)


def _cabinet():
    """A body with a top overhanging at the front (+x): not symmetric under a 180 turn."""
    body = trimesh.creation.box([0.5, 1.0, 1.2])
    body.apply_translation([0, 0, 0.6])
    top = trimesh.creation.box([0.6, 1.0, 0.04])
    top.apply_translation([0.05, 0, 1.22])
    return trimesh.util.concatenate([body, top])


def _seen(mesh, A, cam_dir, n=20000, noise=0.005, outliers=50, seed=0):
    """Points of ``mesh`` placed by the affine ``A`` whose faces look toward
    ``cam_dir`` (what a camera there sees), with noise and a few outliers."""
    rng = np.random.default_rng(seed)
    pts, face = trimesh.sample.sample_surface(mesh, n, seed=seed)
    normals = mesh.face_normals[face] @ np.linalg.inv(A[:3, :3])  # inverse transpose
    vis = normals @ (cam_dir / np.linalg.norm(cam_dir)) > 0.1
    out = (pts @ A[:3, :3].T + A[:3, 3])[vis]
    out += rng.normal(0, noise, out.shape)
    lo, hi = out.min(0), out.max(0)
    return np.r_[out, rng.uniform(lo - 1, hi + 1, (outliers, 3))]


def _true_matrix(mesh, yaw, scale, t):
    lo, hi = mesh.bounds
    anchor = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    f = icp.Fit(yaw, np.asarray(scale), np.asarray(t), anchor, True, 0, 0, 0, 0)
    return f.matrix


def _vertex_error(mesh, A, B):
    v = np.c_[mesh.vertices, np.ones(len(mesh.vertices))]
    return np.abs(v @ (A - B).T)[:, :3].max()


# ------------------------------------------------------------------ boxes


def test_remove_outliers():
    rng = np.random.default_rng(0)
    pts = np.r_[rng.uniform(0, 1, (2000, 3)), [[10, 10, 10], [-5, 3, 0]]]
    kept = remove_outliers(pts)
    assert len(kept) >= 1900 and np.abs(kept).max() <= 1.0


def test_fit_box():
    rng = np.random.default_rng(0)
    yaw = np.radians(25)
    local = rng.uniform([-0.4, -0.2, 0.0], [0.4, 0.2, 1.5], (5000, 3))
    c, s = np.cos(yaw), np.sin(yaw)
    pts = local @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [1.0, 2.0, 0.03]
    box = fit_box(np.r_[pts, [[9, 9, 9]]])
    assert _yaw_diff(box.yaw, yaw) < np.radians(1.5)
    assert box.on_floor and box.bottom == 0.0
    assert np.allclose(sorted(box.size[:2]), [0.4, 0.8], atol=0.03)
    assert box.size[2] == pytest.approx(1.53, abs=0.03)  # reaches down to the floor
    np.testing.assert_allclose(box.center[:2], [1.0, 2.0], atol=0.02)
    # floating object: keeps its own bottom; no floor known: never on the floor
    assert not fit_box(pts + [0, 0, 0.5]).on_floor
    assert not fit_box(pts, floor_known=False).on_floor


def test_box_below_floor_is_not_on_it():
    """A warped scan can put an object wholly under the floor plane: keep its extent
    (a negative height broke the fit on a real scan)."""
    rng = np.random.default_rng(0)
    pts = rng.uniform([0, 0, -0.5], [0.3, 0.3, -0.2], (2000, 3))
    box = fit_box(pts)
    assert not box.on_floor and box.size[2] > 0


# ------------------------------------------------------------------ URDF


def _write_urdf(d: Path):
    """Two box links: a base, and a door on a revolute joint whose origin is turned
    90 degrees about z and moved by (1, 0, 0.5)."""
    (d / "assets").mkdir(parents=True)
    trimesh.creation.box([1.0, 2.0, 3.0]).export(d / "assets/base.obj")
    trimesh.creation.box([0.1, 0.4, 0.2]).export(d / "assets/door.obj")
    (d / "obj.urdf").write_text(
        """<?xml version="1.0"?>
<robot name="object">
  <link name="world" />
  <joint name="world_joint" type="fixed">
    <parent link="world" /><child link="base" /></joint>
  <link name="base"><visual><geometry><mesh filename="assets/base.obj" /></geometry>
    <origin xyz="0 0 1.5" /></visual></link>
  <joint name="hinge" type="revolute">
    <origin xyz="1 0 0.5" rpy="0 0 1.5707963267948966" />
    <parent link="base" /><child link="door" />
    <axis xyz="0 0 1" /><limit lower="0" upper="1.5" /></joint>
  <link name="door"><visual><geometry><mesh filename="assets/door.obj" /></geometry>
    <origin xyz="0.3 0 0" /></visual>
    <collision><geometry><mesh filename="assets/nope.obj" /></geometry></collision></link>
</robot>
"""
    )
    return d / "obj.urdf"


def test_load_urdf_mesh(tmp_path):
    mesh = icp.load_urdf_mesh(_write_urdf(tmp_path))
    # base: [-0.5, 0.5] x [-1, 1] x [0, 3]; door: centre (1, 0.3, 0.5) after the 90 deg
    # turn, size 0.4 x 0.1 x 0.2 -> x up to 1.2
    np.testing.assert_allclose(mesh.bounds, [[-0.5, -1.0, 0.0], [1.2, 1.0, 3.0]], atol=1e-6)


# ------------------------------------------------------------------ ICP


def test_fit_asset_recovers_pose():
    mesh = _cabinet()
    A = _true_matrix(mesh, np.radians(30), [1.2, 0.8, 1.1], [1.0, -0.5, 0.0])
    pts = _seen(mesh, A, np.array([1.0, 0.6, 0.5]))  # front-left, from above
    box = fit_box(pts)
    fit = icp.fit_asset(mesh, pts, box)
    assert _vertex_error(mesh, fit.matrix, A) < 0.03
    assert fit.inliers > 0.7 and not fit.ambiguous
    assert np.degrees(fit.yaw) % 360 == pytest.approx(30, abs=1.5)
    d = fit.to_dict()
    assert json.loads(json.dumps(d)) == d


@pytest.mark.parametrize("yaw_deg", [0, 120, 250])
def test_fit_asset_any_turn(yaw_deg):
    """The box only knows the yaw up to a quarter turn; the four starts find the rest."""
    mesh = _cabinet()
    A = _true_matrix(mesh, np.radians(yaw_deg), [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    a = np.radians(yaw_deg + 40)
    pts = _seen(mesh, A, np.array([np.cos(a), np.sin(a), 0.5]), seed=1)
    fit = icp.fit_asset(mesh, pts, fit_box(pts))
    assert _vertex_error(mesh, fit.matrix, A) < 0.03


def test_symmetric_asset_is_not_ambiguous():
    """A plain box fits as well turned by 180 degrees, but that is the same shape."""
    mesh = trimesh.creation.box([0.6, 0.3, 0.4])
    A = _true_matrix(mesh, np.radians(10), [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    pts = _seen(mesh, A, np.array([1.0, 0.7, 0.6]))
    fit = icp.fit_asset(mesh, pts, fit_box(pts))
    assert not fit.ambiguous
    # same shape in the same place (vertices may swap places under the 180 degree turn)
    v = np.c_[mesh.vertices, np.ones(len(mesh.vertices))]
    got, want = (v @ fit.matrix.T)[:, :3], (v @ A.T)[:, :3]
    assert np.linalg.norm(got[:, None] - want[None], axis=2).min(axis=1).max() < 0.03


def test_one_face_stays_finite():
    """Only the front face seen: point-to-plane alone let the mesh slide off to 1e21."""
    mesh = trimesh.creation.box([0.4, 0.3, 0.3])
    rng = np.random.default_rng(0)
    face = np.c_[np.full(3000, 0.2), rng.uniform(-0.15, 0.15, 3000), rng.uniform(0.7, 1.0, 3000)]
    fit = icp.fit_asset(mesh, face + rng.normal(0, 0.003, face.shape), fit_box(face))
    assert np.isfinite(fit.matrix).all()
    assert np.abs(fit.translation[:2]).max() < 0.5 and fit.inliers > 0.8
    assert fit.translation[2] == pytest.approx(0.7, abs=0.02)  # rests on its lowest point


# ------------------------------------------------------------------ io + script


def test_placements_roundtrip(tmp_path):
    up = np.diag([2.0, 2.0, 2.0, 1.0])
    M = np.eye(4)
    M[:3, 3] = [1, 2, 3]
    p = Placements(
        up, True, [Placement(0, "box", "assets/0/box.urdf", M, {"score": 0.01})], {2: "x"}
    )
    p.save(tmp_path)
    back = Placements.load(tmp_path)
    assert back.get(0).info == {"score": 0.01} and back.skipped == {2: "x"}
    np.testing.assert_allclose(back.to_world(0)[:3, 3], [0.5, 1.0, 1.5])


def _scene(d: Path):
    """A scene with gravity +z, scale 2 m/unit, floor at z = 0.1 units, one cabinet
    (points in model units) with an exported asset, and one object without an asset."""
    from real2proc.geometry.unproject import save_ply
    from real2proc.io.geometry import Geometry
    from real2proc.io.instances import Instances, KeyframeView, ObjectInstance
    from real2proc.io.programs import ObjectParams, Programs

    n, hw = 1, (4, 4)
    Geometry(
        [0], hw, np.eye(3)[None], np.eye(3, 4)[None], np.ones((n, *hw)), np.ones((n, *hw)),
        scale=2.0, gravity=np.array([0.0, 0.0, 1.0]),
    ).save(d / "geometry.npz")  # fmt: skip
    floor = {"normal": [0, 0, 1], "offset": 0.1, "num_inliers": 100, "centroid": [0, 0, 0.1]}
    (d / "scale.json").write_text(json.dumps({"floor": floor}))

    mesh = _cabinet()
    A = _true_matrix(mesh, np.radians(30), [1.0, 1.0, 1.0], [1.0, 0.5, 0.0])
    pts = _seen(mesh, A, np.array([1.0, 0.6, 0.5]))  # upright metres
    save_ply(d / "points/0.ply", (pts + [0, 0, 0.2]) / 2.0)  # -> model units
    (d / "assets/0").mkdir(parents=True)
    mesh.export(d / "assets/0/cab.obj")
    (d / "assets/0/cabinet.urdf").write_text(
        '<robot name="o"><link name="l"><visual><geometry>'
        '<mesh filename="cab.obj" /></geometry></visual></link></robot>'
    )
    # a stale export of another object that had this id in an earlier run: not used
    (d / "assets/0/box.urdf").write_text(
        '<robot name="o"><link name="l"><visual><geometry>'
        '<mesh filename="gone.obj" /></geometry></visual></link></robot>'
    )
    objs = [
        ObjectInstance(i, g, 1.0, {g: 1.0}, [g], 5, 0.9, [KeyframeView(0, 0.9, [0, 0, 1, 1], 0.1)])
        for i, g in enumerate(["cabinet", "box"])
    ]
    objs[0].points, objs[0].num_points = "points/0.ply", len(pts)
    Instances([0], hw, hw, objs, np.zeros((2, 1, *hw), bool)).save(d)
    Programs("ckpt.pt", [ObjectParams(i, o.generator, {}) for i, o in enumerate(objs)]).save(d)
    return mesh, A


def test_run_placement_script(tmp_path):
    mesh, A = _scene(tmp_path)
    script = Path(__file__).parents[1] / "scripts/run_placement.py"
    cmd = [sys.executable, str(script), str(tmp_path), "--ply"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    p = Placements.load(tmp_path)
    assert [o.id for o in p.objects] == [0] and "no asset" in p.skipped[1]
    o = p.get(0)
    assert o.asset == "assets/0/cabinet.urdf" and o.info["box"]["on_floor"]
    assert _vertex_error(mesh, o.matrix, A) < 0.03
    # back to model units: the floor (z = 0.1 units) is under the asset
    v = np.c_[mesh.vertices, np.ones(len(mesh.vertices))] @ p.to_world(0).T
    assert v[:, 2].min() == pytest.approx(0.1, abs=0.01)
    assert (tmp_path / "placed.ply").is_file()
    again = subprocess.run(cmd[:-1], capture_output=True, text=True, check=False)
    assert "skipping" in again.stdout
