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
    """Default: yaw, position and one scale for all axes, from the height."""
    mesh = _cabinet()
    A = _true_matrix(mesh, np.radians(30), [1.3, 1.3, 1.3], [1.0, -0.5, 0.0])
    pts = _seen(mesh, A, np.array([1.0, 0.6, 0.5]))  # front-left, from above
    fit = icp.fit_asset(mesh, pts, fit_box(pts))
    assert _vertex_error(mesh, fit.matrix, A) < 0.03
    assert fit.scale == pytest.approx([1.3] * 3, abs=0.02)
    assert fit.scale[0] == fit.scale[1] == fit.scale[2]
    # (inliers: distance to surface samples, which thin out as the asset is scaled up)
    assert fit.inliers > 0.6 and not fit.ambiguous
    assert np.degrees(fit.yaw) % 360 == pytest.approx(30, abs=1.5)
    # seen with other proportions: still one scale for all three axes
    A = _true_matrix(mesh, np.radians(30), [1.2, 0.8, 1.1], [1.0, -0.5, 0.0])
    pts = _seen(mesh, A, np.array([1.0, 0.6, 0.5]))
    s = icp.fit_asset(mesh, pts, fit_box(pts)).scale
    assert s[0] == s[1] == s[2]
    # the scale is the measured height over the asset's: no limit by default, clipped to
    # height_scale_bounds when given
    assert s[0] == pytest.approx(1.1, abs=0.02)
    A = _true_matrix(mesh, np.radians(30), [3.0, 3.0, 3.0], [1.0, -0.5, 0.0])
    big = _seen(mesh, A, np.array([1.0, 0.6, 0.5]))
    np.testing.assert_allclose(icp.fit_asset(mesh, big, fit_box(big)).scale, [3.0] * 3, atol=0.05)
    bounded = icp.Config(height_scale_bounds=(0.5, 2.0))
    np.testing.assert_allclose(icp.fit_asset(mesh, big, fit_box(big), bounded).scale, [2.0] * 3)
    # a flat asset (a third of the box's height) on a tall object of its footprint: the
    # height would triple it, the footprint keeps it within footprint_slack of the box
    flat = mesh.copy()
    flat.apply_scale([1.0, 1.0, 0.3])
    fit = icp.fit_asset(flat, pts, fit_box(pts))
    longer = (flat.bounds[1] - flat.bounds[0])[:2].max() * fit.scale[0]
    assert fit.scale_limit == "footprint" and fit.scale[0] < 2.0
    assert longer == pytest.approx(1.5 * fit_box(pts).size[:2].max(), rel=1e-6)
    assert icp.fit_asset(mesh, pts, fit_box(pts)).scale_limit == "height"
    no_cap = icp.fit_asset(flat, pts, fit_box(pts), icp.Config(footprint_slack=None))
    assert no_cap.scale_limit == "height" and no_cap.scale[0] > 2.0
    # no scale: placed only
    fit = icp.fit_asset(mesh, pts, fit_box(pts), icp.Config(fit_scale="none"))
    np.testing.assert_array_equal(fit.scale, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="fit_scale"):
        icp.Config(fit_scale="stretch")


def test_fit_asset_recovers_stretch_when_asked():
    mesh = _cabinet()
    A = _true_matrix(mesh, np.radians(30), [1.2, 0.8, 1.1], [1.0, -0.5, 0.0])
    pts = _seen(mesh, A, np.array([1.0, 0.6, 0.5]))  # front-left, from above
    box = fit_box(pts)
    fit = icp.fit_asset(mesh, pts, box, icp.Config(fit_scale="axes"))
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


# --- room step (placement/walls.py)


def _walls_room(yaw_deg=30.0, observed=("-x", "+x", "-y", "+y")):
    """A 4 x 3 m room turned by yaw_deg: x in [-2, 2], y in [-1.5, 1.5] in its frame."""
    from real2proc.io.room import Room, Wall

    pos = {"-x": -2.0, "+x": 2.0, "-y": -1.5, "+y": 1.5}
    return Room(np.eye(4), "living-room", float(np.radians(yaw_deg)), 2.6, False,
                [Wall(s, p, s in observed) for s, p in pos.items()])  # fmt: skip


def _item(
    room, oid, center_room, yaw_rel_deg=0.0, size=(0.6, 0.4, 0.8), points=None, generator="cabinet"
):
    """A box asset (bottom at z = 0) at a room-frame xy centre, turned yaw_rel_deg from
    the room's axes."""
    from real2proc.placement import walls

    box = trimesh.creation.box(size)
    box.apply_translation([0, 0, size[2] / 2])
    c = room.pose()[:2, :2] @ np.asarray(center_room, dtype=float)
    M = np.eye(4)
    M[:3, :3] = icp._rz(room.yaw + np.radians(yaw_rel_deg))
    M[:2, 3] = c
    pts = np.zeros((0, 3)) if points is None else points
    return walls.Item(oid, M, np.asarray(box.vertices), pts, generator)


def _room_xy(room, it, M):
    from real2proc.placement import walls

    fp = walls.footprint(it, M, room)
    return fp.min(0), fp.max(0)


def test_walls_push_through_observed_wall_by_overhang():
    from real2proc.placement import walls

    room = _walls_room()
    cfg = walls.Config(snap_yaw_deg=0, back_to_wall=0)
    # 0.6 wide along x, centred at x = 1.9: 0.2 past the +x wall at 2.0
    it = _item(room, 0, [1.9, 0.0])
    r = walls.fit_inside(room, [it], set(), cfg)[0]
    lo, hi = _room_xy(room, it, r["matrix"])
    assert hi[0] == pytest.approx(2.0 - cfg.clearance, abs=1e-6)
    assert r["info"]["pushed_in"] == pytest.approx(0.2 + cfg.clearance, abs=1e-4)
    np.testing.assert_allclose(r["matrix"][:3, :3], it.matrix[:3, :3])  # turn, size kept
    assert r["matrix"][2, 3] == it.matrix[2, 3]
    # a corner: both walls
    it = _item(room, 1, [-1.9, -1.4])
    lo, _ = _room_xy(room, it, walls.fit_inside(room, [it], set(), cfg)[1]["matrix"])
    np.testing.assert_allclose(lo, [-2.0 + cfg.clearance, -1.5 + cfg.clearance], atol=1e-6)
    # inside already, or in an opening: not touched
    it = _item(room, 2, [0.0, 0.0])
    assert walls.fit_inside(room, [it], set(), cfg)[2]["info"] == {}
    assert walls.fit_inside(room, [_item(room, 3, [1.9, 0])], {3}, cfg) == {}


def test_walls_points_past_a_guessed_wall_grow_the_room():
    from real2proc.placement import walls

    room = _walls_room(observed=("-x", "-y", "+y"))  # +x guessed
    cfg = walls.Config(snap_yaw_deg=0, back_to_wall=0)
    # the object's own points reach x = 2.3 in the room frame: past the guessed wall
    rng = np.random.default_rng(0)
    xy = np.c_[rng.uniform(1.8, 2.3, 500), rng.uniform(-0.2, 0.2, 500)]
    pts = np.c_[xy @ room.pose()[:2, :2].T, rng.uniform(0, 0.8, 500)]
    it = _item(room, 0, [2.0, 0.0], points=pts)  # reaches x = 2.3 too
    M0 = it.matrix.copy()
    r = walls.fit_inside(room, [it], set(), cfg)[0]
    assert room.wall("+x").position > 2.3
    assert room.info["grown_by_placement"]["+x"] > 0.3
    assert "pushed_in" not in r["info"]  # the room grew around it instead
    np.testing.assert_allclose(r["matrix"], M0)
    # an observed wall never moves: the asset does
    room = _walls_room()
    r = walls.fit_inside(room, [_item(room, 0, [2.05, 0.0], points=pts)], set(), cfg)[0]
    assert room.wall("+x").position == 2.0 and "grown_by_placement" not in room.info
    assert r["info"]["pushed_in"] > 0.3


def test_walls_flag_an_asset_longer_than_the_room():
    from real2proc.placement import walls

    room = _walls_room()
    it = _item(room, 0, [0.0, 1.0], size=(5.0, 0.4, 0.8))  # 5 m along a 4 m room
    r = walls.fit_inside(room, [it], set(), walls.Config(snap_yaw_deg=0, back_to_wall=0))[0]
    assert r["info"]["too_big"] == ["x"]
    np.testing.assert_allclose(r["matrix"], it.matrix)


def test_walls_square_and_back_against_the_wall():
    from real2proc.placement import walls

    room = _walls_room()
    cfg = walls.Config()
    # turned 6 degrees off the walls, back 0.2 m from the +y wall
    it = _item(room, 0, [0.0, 1.5 - 0.2 - 0.2], yaw_rel_deg=6.0, size=(1.2, 0.4, 0.8))
    r = walls.fit_inside(room, [it], set(), cfg)[0]
    assert r["info"]["snapped_deg"] == pytest.approx(-6.0, abs=1e-3)
    assert icp._rz(room.yaw)[:2, :2] == pytest.approx(r["matrix"][:2, :2])
    _, hi = _room_xy(room, it, r["matrix"])
    assert hi[1] == pytest.approx(1.5 - cfg.clearance, abs=1e-6)
    assert r["info"]["against_wall"]["side"] == "+y"
    # too far from the wall, too small, too far from square, a guessed wall, or not wall
    # furniture: stays
    for kw, center, yaw, room_ in [
        ({}, [0.0, 0.5], 0.0, _walls_room()),
        ({"size": (0.3, 0.3, 0.3)}, [0.0, 1.3], 0.0, _walls_room()),
        ({}, [0.0, 1.0], 20.0, _walls_room()),
        ({}, [0.0, 1.1], 0.0, _walls_room(observed=("-x", "+x", "-y"))),
        ({"generator": "chair"}, [0.0, 1.1], 0.0, _walls_room()),
    ]:
        it = _item(
            room_,
            0,
            center,
            yaw_rel_deg=yaw,
            size=kw.get("size", (1.2, 0.4, 0.8)),
            generator=kw.get("generator", "cabinet"),
        )
        info = walls.fit_inside(room_, [it], set(), cfg)[0]["info"]
        assert "against_wall" not in info and "snapped_deg" not in info


# --- what objects stand on (placement/support.py)


def _desk(top=0.75, size=(1.2, 0.6)):
    """A table: a 3 cm top at ``top`` on four legs."""
    parts = []
    plate = trimesh.creation.box([size[0], size[1], 0.03])
    plate.apply_translation([0, 0, top - 0.015])
    parts.append(plate)
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg = trimesh.creation.box([0.04, 0.04, top - 0.03])
            leg.apply_translation([sx * (size[0] / 2 - 0.05), sy * (size[1] / 2 - 0.05),
                                   (top - 0.03) / 2])  # fmt: skip
            parts.append(leg)
    return trimesh.util.concatenate(parts)


def test_rest_on_reaches_down_to_the_base():
    from real2proc.placement.obb import Box
    from real2proc.placement.support import rest_on

    # a cabinet whose bottom 14 cm was not seen: on the floor, full height
    cab = Box(np.array([0.0, 0.0, (0.14 + 1.85) / 2]), 0.0, np.array([0.5, 1.0, 1.71]), False, 9)
    b = rest_on(cab, 0.0)
    assert b.bottom == 0.0 and b.size[2] == pytest.approx(1.85) and b.on_floor
    # a bin seen below the floor keeps its height, on the floor
    bin_ = Box(np.array([0.0, 0.0, -0.625]), 0.0, np.array([0.3, 0.3, 0.43]), False, 9)
    b = rest_on(bin_, 0.0)
    assert b.bottom == 0.0 and b.size[2] == pytest.approx(0.43)
    # a box seen from 0.80 on a desk at 0.75: down to the desk, not on the floor
    box = Box(np.array([0.0, 0.0, 0.9]), 0.0, np.array([0.3, 0.3, 0.2]), False, 9)
    b = rest_on(box, 0.75)
    assert b.bottom == pytest.approx(0.75) and b.size[2] == pytest.approx(0.25) and not b.on_floor
    # a box seen 1.5 m up, put on the floor with a 0.3 m limit: dropped at its own height
    high = Box(np.array([0.0, 0.0, 1.6]), 0.0, np.array([0.3, 0.3, 0.2]), False, 9)
    b = rest_on(high, 0.0, max_extend=0.3)
    assert b.bottom == 0.0 and b.size[2] == pytest.approx(0.2)


def test_surface_choose_and_slide():
    from real2proc.placement.support import Config, choose, slide_onto, surface

    cfg = Config()
    yaw = np.radians(30)
    R = icp._rz(yaw)
    desk = _desk().vertices @ R.T + [1.0, 0.5, 0.0]
    s = surface(3, desk, cfg)
    assert s.height == pytest.approx(0.75) and sorted(s.half * 2) == pytest.approx([0.6, 1.2])

    def item(local_xy, size=0.2):  # a square footprint in the desk's frame
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2 + local_xy
        return c @ R[:2, :2].T + [1.0, 0.5]

    floor = surface(9, trimesh.creation.box([3, 3, 0.02]).vertices - [0, 0, 0.01], cfg)
    # seen from 0.80 (its bottom hidden), or sunk to 0.70: on the desk, not the floor
    assert choose(item([0, 0]), 0.80, [s], cfg) is s
    assert choose(item([0, 0]), 0.70, [s], cfg) is s
    assert choose(item([0, 0]), 0.80, [floor, s], cfg) is s  # the closer one
    # far above it, or beside it: the floor
    assert choose(item([0, 0]), 1.30, [s], cfg) is None
    assert choose(item([1.5, 0]), 0.80, [s], cfg) is None

    # a lamp 40% off the desk's end slides until all of it is on the desk
    xy = item([0.6 + 0.02, 0.0], 0.1)
    v = np.c_[xy, np.full(4, 0.75)]
    shift = slide_onto(v, s, cfg)
    q = (xy + shift - s.center) @ s.axes.T
    assert (np.abs(q) <= s.half - cfg.clearance + 1e-9).all()
    assert np.linalg.norm(shift) == pytest.approx(0.07 + cfg.clearance, abs=1e-6)
    assert not slide_onto(np.c_[item([0, 0]), np.full(4, 0.75)], s, cfg).any()  # on it
    assert slide_onto(np.c_[item([0, 0], 0.9), np.full(4, 0.75)], s, cfg) is None  # too big
    # as wide as the desk is deep (0.6): centred on it
    xy = item([0.0, 0.05], 0.62)
    q = (xy + slide_onto(np.c_[xy, np.full(4, 0.75)], s, cfg) - s.center) @ s.axes.T
    assert np.abs(q.min(0) + q.max(0)).min() == pytest.approx(0.0, abs=1e-6)


def test_run_placement_furniture_on_floor_items_on_top(tmp_path):
    """A cabinet seen only above 0.3 m stands on the floor at its full height; a box
    half off its top ends wholly on it; a second box stacks on the first."""
    from real2proc.geometry.unproject import save_ply
    from real2proc.io.geometry import Geometry
    from real2proc.io.instances import Instances, KeyframeView, ObjectInstance
    from real2proc.io.programs import ObjectParams, Programs

    d = tmp_path
    hw = (4, 4)
    Geometry(
        [0], hw, np.eye(3)[None], np.eye(3, 4)[None], np.ones((1, *hw)), np.ones((1, *hw)),
        scale=2.0, gravity=np.array([0.0, 0.0, 1.0]),
    ).save(d / "geometry.npz")  # fmt: skip
    floor = {"normal": [0, 0, 1], "offset": 0.1, "num_inliers": 100, "centroid": [0, 0, 0.1]}
    (d / "scale.json").write_text(json.dumps({"floor": floor}))

    cab = _cabinet()  # 1.24 tall; its top spans x -0.25..0.35, y -0.5..0.5
    yaw = np.radians(30)
    R = icp._rz(yaw)
    A_cab = _true_matrix(cab, yaw, [1.0, 1.0, 1.0], [1.0, 0.5, 0.0])
    box = trimesh.creation.box([0.3, 0.3, 0.3])
    box.apply_translation([0, 0, 0.15])
    # the first box half off the cabinet's +y edge; the second on top of it
    A_box = _true_matrix(box, yaw, [1.0] * 3, R @ [0.05, 0.5, 0.0] + [1.0, 0.5, 1.24])
    A_box2 = _true_matrix(box, yaw, [1.0] * 3, R @ [0.05, 0.5, 0.0] + [1.0, 0.5, 1.54])
    cam = np.array([1.0, 0.6, 0.5])
    clouds = [_seen(cab, A_cab, cam), _seen(box, A_box, cam, n=6000, outliers=0),
              _seen(box, A_box2, cam, n=6000, outliers=0)]  # fmt: skip
    clouds[0] = clouds[0][clouds[0][:, 2] > 0.3]  # the cabinet's bottom is hidden
    objs = []
    for i, (g, mesh, pts) in enumerate(zip(["cabinet", "box", "box"], [cab, box, box], clouds)):
        save_ply(d / f"points/{i}.ply", (pts + [0, 0, 0.2]) / 2.0)
        (d / f"assets/{i}").mkdir(parents=True)
        mesh.export(d / f"assets/{i}/m.obj")
        (d / f"assets/{i}/{g}.urdf").write_text(
            '<robot name="o"><link name="l"><visual><geometry>'
            '<mesh filename="m.obj" /></geometry></visual></link></robot>'
        )
        o = ObjectInstance(
            i, g, 1.0, {g: 1.0}, [g], 5, 0.9, [KeyframeView(0, 0.9, [0, 0, 1, 1], 0.1)]
        )
        o.points, o.num_points = f"points/{i}.ply", len(pts)
        objs.append(o)
    Instances([0], hw, hw, objs, np.zeros((3, 1, *hw), bool)).save(d)
    Programs("ckpt.pt", [ObjectParams(i, o.generator, {}) for i, o in enumerate(objs)]).save(d)

    script = Path(__file__).parents[1] / "scripts/run_placement.py"
    out = subprocess.run([sys.executable, str(script), str(d)], capture_output=True, text=True,
                         check=False)  # fmt: skip
    assert out.returncode == 0, out.stderr
    p = Placements.load(d)

    def placed(o, mesh):
        return mesh.vertices @ o.matrix[:3, :3].T + o.matrix[:3, 3]

    c = placed(p.get(0), cab)
    assert p.get(0).info["support"] == "floor"
    assert c[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert c[:, 2].max() == pytest.approx(1.24, abs=0.03)  # full height: not shrunk
    b = placed(p.get(1), box)
    assert p.get(1).info["support_id"] == 0 and p.get(1).info["slid_onto_support"] > 0.1
    assert b[:, 2].min() == pytest.approx(c[:, 2].max(), abs=1e-6)
    local = (b[:, :2] - [1.0, 0.5]) @ R[:2, :2]  # in the cabinet's frame (yaw 30)
    assert local[:, 1].max() <= 0.5 + 0.02  # wholly on the top
    b2 = placed(p.get(2), box)
    assert p.get(2).info["support_id"] == 1  # stacked
    assert b2[:, 2].min() == pytest.approx(b[:, 2].max(), abs=1e-6)


def test_walls_keep_assets_out_of_a_notch_and_points_shrink_it():
    from real2proc.io.room import Notch
    from real2proc.placement import walls

    room = _walls_room()  # x -2..2, y -1.5..1.5
    room.notches = [Notch("+x+y", 1.0, 0.5)]  # empty: x 1..2, y 0.5..1.5
    cfg = walls.Config(snap_yaw_deg=0, back_to_wall=0)
    # 0.6 x 0.4, centred at (0.9, 0.8): 0.2 into the notch along x, 0.5 along y
    it = _item(room, 0, [0.9, 0.8])
    r = walls.fit_inside(room, [it], set(), cfg)[0]
    lo, hi = _room_xy(room, it, r["matrix"])
    assert hi[0] == pytest.approx(1.0 - cfg.clearance, abs=1e-6)  # out the shorter way
    assert lo[1] == pytest.approx(0.6, abs=1e-6)
    assert r["info"]["out_of_notch"] == pytest.approx(0.2 + cfg.clearance, abs=1e-4)
    # an object's own points in the notch: it shrinks to clear them, keeping it larger
    rng = np.random.default_rng(0)
    xy = np.c_[rng.uniform(1.0, 1.4, 500), rng.uniform(0.5, 1.5, 500)]
    pts = np.c_[xy @ room.pose()[:2, :2].T, rng.uniform(0, 0.8, 500)]
    it = _item(room, 1, [0.0, -1.0], points=pts)
    walls.fit_inside(room, [it], set(), cfg)
    (n,) = room.notches
    assert n.x == pytest.approx(1.4 + cfg.grow_margin, abs=0.02) and n.y == 0.5
    assert room.info["notches_by_placement"] == {"+x+y": "shrunk along x"}
    # points right up to the corner: the notch goes
    xy = np.c_[rng.uniform(1.0, 2.0, 500), rng.uniform(0.5, 1.5, 500)]
    pts = np.c_[xy @ room.pose()[:2, :2].T, rng.uniform(0, 0.8, 500)]
    walls.fit_inside(room, [_item(room, 2, [0.0, -1.0], points=pts)], set(), cfg)
    assert room.notches == [] and room.info["notches_by_placement"] == {"+x+y": "dropped"}
