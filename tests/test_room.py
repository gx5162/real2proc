"""Room stage: room.json, the layout from points (synthetic room with one side unseen,
a leaning wall and furniture in front of a wall), run_room.py on a ray-cast scan, and
the room in assembly (scene.json, glb, sim/room.urdf, the Infinigen build in bpy)."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from real2proc.geometry.unproject import save_ply
from real2proc.io.geometry import Geometry
from real2proc.io.instances import Instances, KeyframeView, ObjectInstance
from real2proc.io.room import Room, Wall
from real2proc.room import layout

ROOT = Path(__file__).parents[1]
YAW = np.radians(30)
LO, HI, HEIGHT = np.array([-1.5, -2.0]), np.array([2.5, 3.0]), 2.5


def _rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _room(**kw) -> Room:
    walls = [Wall("-x", -1.0, False), Wall("+x", 2.0, True, 100, 3.0),
             Wall("-y", -1.5, True, 50, 0.0), Wall("+y", 2.5, False)]  # fmt: skip
    args = {"upright": np.eye(4), "room_type": "kitchen", "yaw": YAW, "height": 2.4,
            "height_observed": False, "walls": walls}  # fmt: skip
    return Room(**{**args, **kw})


# ------------------------------------------------------------------ room.json


def test_room_roundtrip_and_geometry(tmp_path):
    room = _room(info={"yaw_source": "walls"})
    np.testing.assert_allclose(room.size, [3.0, 4.0])
    corners = room.corners()
    np.testing.assert_allclose(corners[0], _rot(YAW) @ [-1.0, -1.5])
    np.testing.assert_allclose(corners[2], _rot(YAW) @ [2.0, 2.5])
    assert room.contains(np.array([_rot(YAW) @ [1.9, 0.0], _rot(YAW) @ [2.1, 0.0]])).tolist() == [
        True,
        False,
    ]
    assert not room.contains(np.array([_rot(YAW) @ [1.9, 0.0]]), margin=0.2)[0]
    room.save(tmp_path)
    back = Room.load(tmp_path)
    assert back.room_type == "kitchen" and back.yaw == pytest.approx(YAW)
    assert back.walls == room.walls and back.info == {"yaw_source": "walls"}
    # Infinigen's outline: half a wall outside the inside on every side
    shape = room.floor_plan(0.2)["rooms"]["kitchen_0/0"]["shape"]
    np.testing.assert_allclose(shape.bounds, [-1.1, -1.6, 2.1, 2.6])


def test_room_openings_roundtrip(tmp_path):
    from real2proc.io.room import Opening

    door = Opening(4, "door", "+x", 0.2, 1.1, 0.0, 2.0, 7, 0.03)
    room = _room(openings=[door])
    assert room.along("+x") == 1 and room.along("-y") == 0
    assert door.width == pytest.approx(0.9) and door.height == 2.0
    room.save(tmp_path)
    assert Room.load(tmp_path).openings == [door]
    with pytest.raises(ValueError, match="kind"):
        Opening(4, "hatch", "+x", 0.2, 1.1, 0.0, 2.0)
    with pytest.raises(ValueError, match="empty"):
        Opening(4, "door", "+x", 1.1, 0.2, 0.0, 2.0)


def test_room_rejects_bad_rooms():
    with pytest.raises(ValueError, match="one wall per side"):
        _room(walls=[Wall("-x", 0.0, False)] * 4)
    with pytest.raises(ValueError, match="room type"):
        _room(room_type="garage")
    with pytest.raises(ValueError, match="empty room"):
        _room(height=0.0)


def _l_room(**kw) -> Room:
    """_room with its +x+y corner cut out: x 0.5..2.0, y 1.0..2.5 (room frame)."""
    from real2proc.io.room import Notch

    return _room(notches=[Notch("+x+y", 0.5, 1.0)], **kw)


def test_room_with_a_notch(tmp_path):
    room = _l_room()
    np.testing.assert_allclose(room.outline(), [[-1.0, -1.5], [2.0, -1.5], [2.0, 1.0],
                                                [0.5, 1.0], [0.5, 2.5], [-1.0, 2.5]])  # fmt: skip
    edges = room.edges()
    assert [(e.side, e.position) for e in edges] == [
        ("-y", -1.5),
        ("+x", 2.0),
        ("+y", 1.0),
        ("+x", 0.5),
        ("+y", 2.5),
        ("-x", -1.0),
    ]
    # the box's +x wall is seen, and stays seen where it is left; the notch's are not
    assert [e.observed for e in edges] == [True, True, False, False, False, False]
    assert [e.box for e in edges] == [True, True, False, False, True, True]
    assert (edges[1].start, edges[1].end) == (-1.5, 1.0)
    assert edges[2].convex == (False, True) and edges[3].convex == (False, True)
    inside = np.array([[0.0, 2.0], [1.5, 0.0], [1.5, 2.0], [0.6, 1.1]])
    assert room.contains(inside @ _rot(YAW).T).tolist() == [True, True, False, False]
    shape = room.floor_plan(0.2)["rooms"]["kitchen_0/0"]["shape"]
    assert shape.area == pytest.approx(3.2 * 4.2 - 1.5 * 1.5)  # grown by half a wall
    room.save(tmp_path)
    assert Room.load(tmp_path).notches == room.notches
    from real2proc.io.room import Notch

    with pytest.raises(ValueError, match="not inside the box"):
        _room(notches=[Notch("+x+y", 2.5, 1.0)])
    with pytest.raises(ValueError, match="two notches"):
        _room(notches=[Notch("+x+y", 0.5, 1.0), Notch("+x+y", 0.0, 0.0)])


# ------------------------------------------------------------------ layout


def _scan(ceiling: bool, seed: int = 0):
    """Upright points of a room turned by YAW: floor, walls -y / +x / +y (the -x side
    unseen), +x leaning 10 degrees, an unmasked cabinet front 0.4 m inside +x, and
    optionally a ceiling. Cameras near the middle."""
    rng = np.random.default_rng(seed)
    n = 6000

    def uni(lo, hi, k=n):
        return rng.uniform(lo, hi, k)

    (x0, y0), (x1, y1) = LO, HI
    z = uni(0, HEIGHT)
    parts = [
        np.c_[uni(x0, x1), uni(y0, y1), np.zeros(n)],  # floor
        np.c_[x1 + np.tan(np.radians(10)) * (z - HEIGHT / 2), uni(y0, y1), z],  # +x leans
        np.c_[uni(x0, x1), np.full(n, y0), uni(0, HEIGHT)],
        np.c_[uni(x0, x1), np.full(n, y1), uni(0, HEIGHT)],
        np.c_[np.full(n // 2, x1 - 0.4), uni(-1, 1, n // 2), uni(0, 0.9, n // 2)],  # cabinet
    ]
    if ceiling:
        parts.append(np.c_[uni(x0, x1), uni(y0, y1), np.full(n, HEIGHT)])
    p = np.concatenate(parts)
    p += rng.normal(0, 0.01, p.shape)
    p[:, :2] = p[:, :2] @ _rot(YAW).T
    cams = np.c_[rng.uniform(-0.3, 0.3, (10, 2)) @ _rot(YAW).T, np.full(10, 1.5)]
    return p, cams


@pytest.mark.parametrize("ceiling", [False, True])
def test_estimate_room(ceiling):
    points, cams = _scan(ceiling)
    objects = np.array([[*(_rot(YAW) @ [0.5, 2.8]), 1.0]])  # an object by the +y wall
    room = layout.estimate(points, objects, cams, ["cabinet", "oven"], np.eye(4), layout.Config())
    assert np.degrees(room.yaw) == pytest.approx(30, abs=1)
    assert room.room_type == "kitchen"
    for side, want in (("+x", HI[0]), ("-y", LO[1]), ("+y", HI[1])):
        w = room.wall(side)
        assert w.observed and w.position == pytest.approx(want, abs=0.05), side
    assert room.wall("+x").tilt_deg == pytest.approx(10, abs=2)
    used = {e["used"] for e in room.info["planes"] if e.get("side") == "+x"}
    assert used == {"wall", "inner"}  # the cabinet front is not the wall
    # unseen: past the floor points and the cameras
    w = room.wall("-x")
    assert not w.observed and LO[0] - 0.4 < w.position < LO[0]
    if ceiling:
        assert room.height_observed and room.height == pytest.approx(HEIGHT, abs=0.03)
    else:
        assert not room.height_observed and room.height == pytest.approx(2.6)
    assert room.contains(cams).all() and room.contains(objects).all()


def test_estimate_room_without_walls():
    """Only floor seen: yaw from the floor's outline, every wall closed past it."""
    rng = np.random.default_rng(1)
    xy = np.c_[rng.uniform(-1, 1, 5000), rng.uniform(-2, 2, 5000)] @ _rot(np.radians(20)).T
    points = np.c_[xy, rng.normal(0, 0.005, 5000)]
    cams = np.array([[0.0, 0.0, 1.5]])
    room = layout.estimate(points, np.zeros((0, 3)), cams, [], np.eye(4), layout.Config())
    assert room.info["yaw_source"] == "footprint" and room.room_type == "living-room"
    assert np.degrees(room.yaw) == pytest.approx(20, abs=1.5)
    assert not any(w.observed for w in room.walls)
    np.testing.assert_allclose(room.size, [2.0 + 0.6, 4.0 + 0.6], atol=0.1)


def test_estimate_room_cuts_out_an_empty_corner():
    """An L-shaped scan (the +x+y quarter never seen, cameras in the rest): the box
    around it loses that corner; a rectangular scan keeps its box."""
    rng = np.random.default_rng(2)
    n = 20000
    xy = np.c_[rng.uniform(0, 6, n), rng.uniform(0, 5, n)]
    xy = xy[~((xy[:, 0] > 3) & (xy[:, 1] > 2.5))]  # floor of an L
    points = np.c_[xy, np.zeros(len(xy))]
    # the camera path (keyframes in order) stays in the L
    cams = np.array([[5.0, 1.0, 1.5], [1.0, 1.0, 1.5], [1.5, 4.0, 1.5]])
    room = layout.estimate(points, np.zeros((0, 3)), cams, [], np.eye(4), layout.Config())
    assert np.degrees(room.yaw) == pytest.approx(0, abs=1)
    (notch,) = room.notches
    assert notch.corner == "+x+y"
    # the cut is notch_margin clear of the floor seen (to a grid cell, and the yaw found
    # from the outline is a degree off: 0.1 m over the 6 m room)
    assert notch.x == pytest.approx(3.0 + 0.3, abs=0.25)
    assert notch.y == pytest.approx(2.5 + 0.3, abs=0.25)
    assert room.contains(cams).all()
    assert not room.contains(np.array([[5.0, 4.0, 0.0]]))[0]
    # the same scan as a rectangle: no notch; nor with notches off
    points = np.c_[rng.uniform(0, 6, n), rng.uniform(0, 5, n), np.zeros(n)]
    room = layout.estimate(points, np.zeros((0, 3)), cams, [], np.eye(4), layout.Config())
    assert room.notches == []
    points = np.c_[xy, np.zeros(len(xy))]
    off = layout.estimate(
        points, np.zeros((0, 3)), cams, [], np.eye(4), layout.Config(notches=False)
    )
    assert off.notches == []


def test_notches_keep_the_room_in_one_piece():
    """Two empty corners that would leave only a 0.6 m strip between them: the larger
    is cut, the other left."""
    rng = np.random.default_rng(3)
    xy = np.c_[rng.uniform(0, 6, 20000), rng.uniform(0, 5, 20000)]
    # empty: x > 3 for y > 2.8, and x > 3.5 for y < 2.2 (a 0.6 m strip between)
    empty = ((xy[:, 0] > 3) & (xy[:, 1] > 2.8)) | ((xy[:, 0] > 3.5) & (xy[:, 1] < 2.2))
    xy = xy[~empty]
    points = np.c_[xy, np.zeros(len(xy))]
    cams = np.array([[1.0, 1.0, 1.5], [1.0, 4.0, 1.5]])
    cfg = layout.Config(notch_margin=0.0, camera_clearance=0.3)
    room = layout.estimate(points, np.zeros((0, 3)), cams, [], np.eye(4), cfg)
    # +x+y is 0.5 m wider along x than +x-y, as tall
    assert [n.corner for n in room.notches] == ["+x+y"]
    assert "left out" in room.info["notches"]["+x-y"]


def test_room_type_rules():
    cfg = layout.Config(room_types={"bedroom": ["bed"], "kitchen": ["oven"]})
    assert layout.room_type(["oven", "cabinet"], cfg) == "kitchen"
    assert layout.room_type(["cabinet"], cfg) == "living-room"
    with pytest.raises(ValueError, match="unknown room settings"):
        layout.Config.from_dict({"walls": 4})


# ------------------------------------------------------------------ run_room.py


DOOR = ("+x", 0.0, 0.9, 0.0, 2.0)  # wall, start, end along it, bottom, top
WINDOW = ("+y", 0.5, 1.7, 1.0, 2.0)


def _raycast_scene(d: Path, scale: float = 2.0, cam_height: float = 1.4):
    """A scan of the room LO..HI x 0..HEIGHT (turned by YAW) from one spot, by cameras
    turning about the vertical and looking towards +x only, so the -x wall is unseen.
    World = first camera (OpenCV axes, y down), model units = metres / scale.

    Stage B objects: 0 an oven (on the floor), 1 a door in the +x wall (DOOR), 2 a
    window in the +y wall (WINDOW), 3 a "door" that is a patch of floor away from the
    walls (like a cabinet door, not in a wall)."""
    h, w, f = 96, 128, 64.0
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    turns = np.radians([-60, -30, 0, 30, 60]) + YAW  # room +x is at yaw YAW
    n = len(turns)
    # upright = scale * R_up @ world + t (geometry.scale.upright_transform for up = -y)
    R_up = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    o = np.array([0.0, 0.0, cam_height])
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))  # unproject_depth
    rays_cam = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1).reshape(-1, 3)
    exts, depths, hits = [], [], []
    for a in turns:
        # camera looking along upright direction a (scene yaw a): world-to-camera
        look = R_up.T @ [np.cos(a), np.sin(a), 0]
        down = np.array([0.0, 1.0, 0.0])
        R = np.stack([np.cross(down, look), down, look])  # rows: camera axes in world
        exts.append(np.c_[R, np.zeros(3)])
        d_room = rays_cam @ R @ R_up.T  # upright, metres per unit z-depth / scale
        d_room[:, :2] = d_room[:, :2] @ _rot(YAW)  # into the room frame
        lo, hi = np.r_[LO, 0.0], np.r_[HI, HEIGHT]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d_room > 0, (hi - o) / d_room, (lo - o) / d_room)
        t = np.where(np.isfinite(t) & (t > 0), t, np.inf).min(axis=1)  # metres along d
        depths.append((t / scale).reshape(h, w))
        hits.append(o + t[:, None] * d_room)  # room frame
    hits = np.array(hits).reshape(n, h, w, 3)
    Geometry(
        np.arange(n), (h, w), np.repeat(K[None], n, 0), np.array(exts), np.array(depths),
        np.ones((n, h, w)), scale=scale, gravity=np.array([0.0, -1.0, 0.0]),
    ).save(d / "geometry.npz")  # fmt: skip
    floor_c = [0.0, cam_height / scale, 0.0]  # world y is down
    floor = {"normal": [0, -1, 0], "offset": 0.0, "num_inliers": 100, "centroid": floor_c}
    (d / "scale.json").write_text(json.dumps({"floor": floor}))

    x, y, z = hits[..., 0], hits[..., 1], hits[..., 2]

    def on_wall(side, a, b, z0, z1):
        axis, along = (x, y) if side[1] == "x" else (y, x)
        pos = HI["xy".index(side[1])] if side[0] == "+" else LO["xy".index(side[1])]
        return (np.abs(axis - pos) < 1e-6) & (along > a) & (along < b) & (z > z0) & (z < z1)

    masks = np.array([
        (np.abs(z) < 1e-6) & (np.abs(x - 2.1) < 0.2) & (np.abs(y - 1.5) < 0.2),  # oven
        on_wall(*DOOR),
        on_wall(*WINDOW),
        (np.abs(z) < 1e-6) & (np.abs(x - 2.0) < 0.2) & (np.abs(y + 1.0) < 0.2),  # floor
    ])  # fmt: skip
    objs = []
    for i, g in enumerate(["oven", "door", "window", "door"]):
        room_pts = hits[masks[i]]
        up = room_pts.copy()
        up[:, :2] = room_pts[:, :2] @ _rot(YAW).T
        save_ply(d / f"points/{i}.ply", (up - [0, 0, cam_height]) @ R_up / scale)
        views = [KeyframeView(k, 0.9, [0, 0, 1, 1], 0.02) for k in range(n) if masks[i, k].any()]
        objs.append(ObjectInstance(i, g, 1.0, {g: 1.0}, [g], 5, 0.9, views,
                                   points=f"points/{i}.ply", num_points=len(up)))  # fmt: skip
    Instances(np.arange(n), (h, w), (h, w), objs, masks).save(d)


def test_run_room_script(tmp_path):
    import yaml

    _raycast_scene(tmp_path)
    cfg = yaml.safe_load((ROOT / "configs/room.yaml").read_text())
    cfg["materials"]["enabled"] = False  # tested on their own below
    (tmp_path / "room.yaml").write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, str(ROOT / "scripts/run_room.py"), str(tmp_path),
           "--config", str(tmp_path / "room.yaml"), "--ply"]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    room = Room.load(tmp_path)
    assert room.room_type == "kitchen" and room.height_observed
    assert room.height == pytest.approx(HEIGHT, abs=0.05)
    assert np.degrees(room.yaw) % 90 == pytest.approx(30, abs=1)
    for side, want in (("+x", HI[0]), ("-y", LO[1]), ("+y", HI[1])):
        assert room.wall(side).observed, side
        assert room.wall(side).position == pytest.approx(want, abs=0.05), side
    assert not room.wall("-x").observed and room.wall("-x").position < -0.5
    # the door and the window, as wide and tall as their points; the floor patch, flat on
    # the floor, has no height in its closest wall
    by_id = {o.object_id: o for o in room.openings}
    assert sorted(by_id) == [1, 2]
    for oid, (side, a, b, z0, z1) in ((1, DOOR), (2, WINDOW)):
        o = by_id[oid]
        assert o.side == side and o.num_views >= 2
        np.testing.assert_allclose([o.start, o.end, o.bottom, o.top], [a, b, z0, z1], atol=0.1)
    assert by_id[1].kind == "door" and by_id[1].bottom == 0.0
    assert "too small in wall +x" in room.info["openings_rejected"]["3"]
    ply = trimesh.load(tmp_path / "room.ply")
    np.testing.assert_allclose(ply.bounds[:, 2], [0.0, room.height], atol=1e-3)
    again = subprocess.run(cmd[:-1], capture_output=True, text=True, check=False)
    assert "skipping" in again.stdout


# ------------------------------------------------------------------ assembly


def _placed_box(d: Path, position):
    """params.json, placements.json and instances.json for one box (URDF in assets/0/)
    placed at ``position``, unturned and unstretched."""
    from real2proc.io.placements import Placement, Placements
    from real2proc.io.programs import ObjectParams, Programs

    (d / "assets/0").mkdir(parents=True)
    trimesh.creation.box([0.4, 0.4, 0.4]).export(d / "assets/0/box.obj")
    (d / "assets/0/box.urdf").write_text(
        '<robot name="o"><link name="l"><visual><geometry>'
        '<mesh filename="box.obj" /></geometry></visual></link></robot>'
    )
    obj = ObjectInstance(0, "box", 0.9, {"box": 1.0}, ["box"], 5, 0.9,
                         [KeyframeView(0, 0.9, [0, 0, 1, 1], 0.1)])  # fmt: skip
    Instances([0], (4, 4), (4, 4), [obj], np.zeros((1, 1, 4, 4), bool)).save(d)
    Programs("ckpt.pt", [ObjectParams(0, "box", {}, seed=7)]).save(d)
    matrix = np.eye(4)
    matrix[:3, 3] = position
    info = {"inliers": 0.9, "score": 0.01, "ambiguous": False}
    Placements(np.eye(4), True, [Placement(0, "box", "assets/0/box.urdf", matrix, info)]).save(d)


def test_openings_go_in_the_closest_wall():
    """A door 0.4 m in front of a wall the scan never saw still goes in that wall, as
    wide and tall as its points, where it is along the wall; a window behind a seen
    wall goes in that one; too few points or too small: none."""
    from real2proc.room.openings import Config, locate

    room = _room()  # -x not seen, at -1.0 in the room frame
    rng = np.random.default_rng(0)
    R = np.eye(3)
    R[:2, :2] = _rot(YAW)
    n = 3000
    q = np.c_[np.full(n, -0.6), rng.uniform(0.2, 1.1, n), rng.uniform(0.3, 2.0, n)]
    o, why = locate(room, 7, "door", q @ R.T, Config(), num_views=4)
    assert why == "" and o.side == "-x" and o.position == -1.0 and o.num_views == 4
    assert o.wall_dist == pytest.approx(0.4, abs=0.01)
    # a door reaches the floor, whatever was seen of its bottom
    np.testing.assert_allclose([o.start, o.end, o.bottom, o.top], [0.2, 1.1, 0.0, 2.0], atol=0.05)
    # 0.1 m behind the seen +x wall (at 2.0): in that wall, from 0.3 m up as a window
    q[:, 0] = 2.1
    o, why = locate(room, 7, "window", q @ R.T, Config())
    assert o.side == "+x" and o.bottom == pytest.approx(0.3, abs=0.05)
    assert locate(room, 7, "window", q[:10] @ R.T, Config())[1].startswith("too few")
    q[:, 2] = rng.uniform(1.0, 1.1, n)
    assert locate(room, 7, "window", q @ R.T, Config())[1].startswith("too small")


def test_openings_go_in_a_notch_wall():
    """A door on the wall of a notch (not the box's) is in that wall, at its position."""
    from real2proc.room.openings import Config, locate

    room = _l_room()  # notch walls: +x at x = 0.5 (y 1.0..2.5), +y at y = 1.0 (x 0.5..2.0)
    rng = np.random.default_rng(0)
    R = np.eye(3)
    R[:2, :2] = _rot(YAW)
    n = 3000
    q = np.c_[np.full(n, 0.5), rng.uniform(1.4, 2.2, n), rng.uniform(0.05, 2.0, n)]
    o, why = locate(room, 3, "door", q @ R.T, Config())
    assert why == "" and o.side == "+x" and o.position == pytest.approx(0.5)
    np.testing.assert_allclose([o.start, o.end], [1.4, 2.2], atol=0.05)
    assert room.edge_of(o) == room.edges()[3]


def test_notch_walls_in_assembly():
    """An L-shaped room: floor and ceiling cover the L, every wall of the outline is a
    quad facing in and a slab outside it, with a door's hole in a notch wall."""
    from real2proc.assembly.room import boxes, cutters, surfaces
    from real2proc.io.room import Opening

    door = Opening(1, "door", "+x", 1.4, 2.2, 0.0, 2.0, position=0.5)
    room = _l_room(openings=[door])
    quads = surfaces(room)
    assert quads["floor"].area == pytest.approx(3.0 * 4.0 - 1.5 * 1.5)
    assert quads["ceiling"].area == pytest.approx(3.0 * 4.0 - 1.5 * 1.5)
    walls = {k: m for k, m in quads.items() if k.startswith("wall")}
    area = sum(m.area for m in walls.values())
    assert area == pytest.approx(14.0 * room.height - 0.8 * 2.0)  # perimeter 14 m, a door
    for name, m in walls.items():  # each faces into the room
        c, nrm = m.triangles_center[0], m.face_normals[0]
        assert room.contains((c + 0.05 * nrm)[None])[0], name
        assert not room.contains((c - 0.05 * nrm)[None])[0], name
    notch_x = [k for k in walls if k.startswith("wall_notch") and k.split(".")[0].endswith("+x")]
    assert len(notch_x) == 3  # beside, above, beside the door
    for k in notch_x:
        local = walls[k].vertices[:, :2] @ _rot(YAW)
        np.testing.assert_allclose(local[:, 0], 0.5, atol=1e-9)
    # slabs: the floor covers the L grown by the wall, the notch's walls stand past it
    t = 0.1
    b = boxes(room, t)
    floor = sum(s[0] * s[1] for k, (s, c) in b.items() if k.startswith("floor"))
    assert floor == pytest.approx(3.2 * 4.2 - 1.5 * 1.5)
    size, centre = b["wall_notch0_+y"]
    assert centre[1] == pytest.approx(1.0 + t / 2)
    assert centre[0] - size[0] / 2 == pytest.approx(0.5)  # meets the other notch wall
    assert centre[0] + size[0] / 2 == pytest.approx(2.0 + t)  # fills the outer corner
    ((lo, hi),) = cutters(room, t)
    assert lo[0] < 0.5 < 0.5 + t < hi[0]


def test_wall_pieces_and_opening_matrix():
    from real2proc.assembly.room import cutters, opening_matrix, wall_pieces
    from real2proc.io.room import Opening

    door = Opening(1, "door", "+x", 0.2, 1.0, 0.0, 2.0)
    window = Opening(2, "window", "+x", 1.5, 2.3, 1.0, 1.8)
    room = _room(openings=[door, window])
    pieces = wall_pieces(room, "+x", -1.5, 2.5)
    area = sum((a1 - a0) * (z1 - z0) for a0, a1, z0, z1 in pieces)
    assert area == pytest.approx(4.0 * 2.4 - 0.8 * 2.0 - 0.8 * 0.8)
    for a0, a1, z0, z1 in pieces:  # no piece covers either hole
        for o in (door, window):
            assert a1 <= o.start + 1e-9 or a0 >= o.end - 1e-9 or z1 <= o.bottom + 1e-9 or (
                z0 >= o.top - 1e-9)  # fmt: skip
    assert wall_pieces(room, "-y", -1.0, 2.0) == [(-1.0, 2.0, 0.0, 2.4)]
    (lo, hi), _ = cutters(room, 0.2)
    assert lo[0] < room.hi[0] and hi[0] > room.hi[0] + 0.2 and lo[2] == pytest.approx(0.001)

    # a door asset 0.8 wide, 2.1 tall, 6 cm thick, its x as the asset's front
    bounds = np.array([[-0.03, -0.4, 0.0], [0.03, 0.4, 2.1]])
    M = opening_matrix(room, door, bounds, 0.2)
    corners = np.array([[x, y, z, 1] for x in bounds[:, 0] for y in bounds[:, 1]
                        for z in bounds[:, 2]]) @ M.T  # fmt: skip
    local = corners[:, :3].copy()
    local[:, :2] = corners[:, :2] @ _rot(YAW)  # room frame
    np.testing.assert_allclose(local[:, 1].min(), 0.2, atol=1e-9)
    np.testing.assert_allclose(local[:, 1].max(), 1.0, atol=1e-9)
    np.testing.assert_allclose(local[:, 2].min(), 0.0, atol=1e-9)
    np.testing.assert_allclose(local[:, 2].max(), 2.0, atol=1e-9)
    np.testing.assert_allclose(local[:, 0].mean(), 2.0 + 0.1, atol=1e-9)  # mid-wall
    front = M[:3, :3] @ [1.0, 0.0, 0.0]
    assert (front[:2] @ _rot(YAW))[0] < 0  # the asset's +x faces into the room


def test_room_in_assembly(tmp_path):
    from real2proc.assembly.room import boxes
    from real2proc.assembly.scene import Z_UP_TO_Y_UP, compose, export_glb
    from real2proc.io.scene import Scene
    from real2proc.placement.icp import load_urdf_mesh

    _placed_box(tmp_path, [0.5, 0.5, 0.2])
    room = _room(upright=np.eye(4))
    room.save(tmp_path)
    scene = compose(tmp_path, room_seed=3, wall_thickness=0.1)
    np.testing.assert_allclose(scene.objects[0].pose[:3, 3], [0.5, 0.5, 0.2], atol=1e-9)
    assert scene.room.seed == 3 and scene.room.sim == "sim/room.urdf"
    scene.save(tmp_path)
    back = Scene.load(tmp_path).room
    assert back.wall_thickness == 0.1 and back.layout.walls == room.walls

    # sim: six slabs, the floor's top at z = 0 and the walls just outside lo / hi
    links = ET.parse(tmp_path / "sim/room.urdf").getroot().findall("link/collision")
    assert len(links) == 6
    size, centre = boxes(room, 0.1)["wall_+x"]
    assert centre[0] - size[0] / 2 == pytest.approx(room.hi[0])
    size, centre = boxes(room, 0.1)["floor"]
    assert centre[2] + size[2] / 2 == pytest.approx(0.0)

    glb = trimesh.load(export_glb(tmp_path, scene))
    assert "floor" not in glb.graph.nodes_geometry  # the room's floor replaces it
    T, geom = glb.graph.get("room_wall_+x")
    wall = glb.geometry[geom].copy()
    wall.apply_transform(np.linalg.inv(Z_UP_TO_Y_UP) @ T)
    local = wall.vertices[:, :2] @ _rot(YAW)  # back into the room frame
    np.testing.assert_allclose(local[:, 0], room.hi[0], atol=1e-6)
    np.testing.assert_allclose(wall.bounds[:, 2], [0.0, room.height], atol=1e-6)
    # the quad faces into the room
    inward = -(_rot(YAW) @ [1.0, 0.0])
    assert wall.face_normals[0][:2] @ inward > 0.99

    # the box as a "window" in the +x wall: it goes in the opening, the wall gets a hole
    from real2proc.io.room import Opening

    room.openings = [Opening(0, "window", "+x", 0.5, 1.5, 1.0, 1.8)]
    room.save(tmp_path)
    scene = compose(tmp_path, wall_thickness=0.1)
    (o,) = scene.objects
    assert o.source["opening"]["side"] == "+x"
    np.testing.assert_allclose(o.stretch, [1.0, 1.0 / 0.4, 0.8 / 0.4], atol=1e-9)
    placed = load_urdf_mesh(tmp_path / o.sim)
    placed.apply_transform(o.pose)
    local = placed.vertices.copy()
    local[:, :2] = placed.vertices[:, :2] @ _rot(YAW)
    np.testing.assert_allclose(local.min(0)[1:], [0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(local.max(0)[1:], [1.5, 1.8], atol=1e-6)
    glb = trimesh.load(export_glb(tmp_path, scene))
    walls = [n for n in glb.graph.nodes_geometry if n.startswith("room_wall_+x")]
    assert len(walls) == 4  # left, below, above, right of the window
    links = ET.parse(tmp_path / "sim/room.urdf").getroot().findall("link/collision")
    assert len(links) == 6 + 3

    # a window in no wall is left out, never left standing in the room
    from real2proc.io.programs import ObjectParams, Programs

    Programs("ckpt.pt", [ObjectParams(0, "window", {}, seed=7)]).save(tmp_path)
    room.openings = []
    room.info["openings_rejected"] = {"0": "window: not on a wall"}
    room.save(tmp_path)
    scene = compose(tmp_path, write_sim=False, log=lambda *a: None)
    assert scene.objects == [] and "in no wall" in scene.skipped[0]


BLEND_CHECK = """
import json, sys, numpy as np
from pathlib import Path
import bpy
from real2proc.assembly.room import build_blend
from real2proc.io.room import Room

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
room = Room.load(sys.argv[1])
build_blend(room, 0, 0.2)
inv = np.linalg.inv(room.pose())
out = {}
for o in bpy.data.objects:
    kind = o.name.rsplit(".", 1)[-1]
    if o.type == "MESH" and kind in ("floor", "wall", "ceiling", "exterior", "exterior_roof"):
        mw = np.array(o.matrix_world)
        v = np.array([x.co for x in o.data.vertices]) @ mw[:3, :3].T + mw[:3, 3]
        v = v @ inv[:3, :3].T
        out[kind] = [v.min(0).tolist(), v.max(0).tolist(), o.hide_viewport, o.hide_render,
                     [m.name for m in o.data.materials if m]]
skirt = [o for c in bpy.data.collections if c.name == "skirting" for o in c.objects]
z = [((np.array(o.matrix_world) @ np.r_[np.array(o.bound_box).mean(0), 1])[2], o.hide_viewport)
     for o in skirt]
out["skirting"] = z
# highest point of each skirting board: no stray boolean faces up the doorway
out["skirting_top"] = sorted(max((np.array(o.matrix_world) @ np.r_[v.co, 1])[2]
                                 for v in o.data.vertices) for o in skirt)
from mathutils import Vector
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
P = room.pose()
rays = {}
# name -> ray origin (room frame) cast along the room's +x, 1 m at most
spec = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {
    "door": [room.hi[0] - 0.5, 0.6, 1.0], "door_floor": [room.hi[0] - 0.5, 0.6, 0.05],
    "beside": [room.hi[0] - 0.5, -1.0, 1.0]}
for name, start in spec.items():
    o_ = P[:3, :3] @ start
    d_ = P[:3, :3] @ [1.0, 0.0, 0.0]
    hit, loc, _, _, ob, _ = bpy.context.scene.ray_cast(dg, Vector(o_), Vector(d_), distance=1.0)
    rays[name] = [ob.name, (inv[:3, :3] @ np.array(loc))[0]] if hit else None
out["rays"] = rays
print(json.dumps({"room": out}))
"""


def test_room_build_blend(tmp_path):
    from real2proc.io.room import Opening

    pytest.importorskip("bpy")
    room = _room(upright=np.eye(4), openings=[Opening(1, "door", "+x", 0.2, 1.0, 0.0, 2.0)])
    base = "infinigen.assets.materials.ceramic"
    room.materials = {"wall": {"material": f"{base}.plaster.Plaster", "seed": 3},
                      "floor": {"material": f"{base}.tile.Tile", "seed": 1}}  # fmt: skip
    room.save(tmp_path)
    out = subprocess.run([sys.executable, "-c", BLEND_CHECK, str(tmp_path)], capture_output=True,
                         text=True, check=False, timeout=600)  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(next(x for x in out.stdout.splitlines() if x.startswith('{"room"')))["room"]
    skirting = res.pop("skirting")
    assert res.pop("skirting_top")[0] < 0.3  # the floor's, also beside the doorway
    # the doorway is cut through the wall and the skirting; the wall beside it is whole
    rays = res.pop("rays")
    assert rays["door"] is None and rays["door_floor"] is None
    assert rays["beside"][0].endswith(".wall")
    # the walls' outside is shown, in the wall's material; the roof is hidden in the
    # viewport with the ceiling (both render)
    ext, roof = res.pop("exterior"), res.pop("exterior_roof")
    assert not ext[2] and not ext[3] and ext[4] == res["wall"][4]
    assert roof[2] and not roof[3] and roof[4] == res["wall"][4]
    assert roof[0][2] == pytest.approx(roof[1][2]) and roof[0][2] > room.height  # flat, on top
    assert ext[1][2] <= room.height + 0.2 + 1e-3  # no roof left above the walls
    assert set(res) == {"floor", "wall", "ceiling"}
    # skirting boards along the floor (shown) and the ceiling (hidden with it)
    assert len(skirting) == 2
    (z_floor, floor_hidden), (z_ceil, ceil_hidden) = sorted(skirting)
    assert z_floor < 0.3 and not floor_hidden
    assert z_ceil > room.height - 0.3 and ceil_hidden
    assert any("plaster" in m for m in res["wall"][4])  # the materials room.json picked
    assert any("tile" in m for m in res["floor"][4])
    inside = [[*room.lo, 0.0], [*room.hi, room.height]]
    for kind, (lo, hi, hidden, no_render, materials) in res.items():
        assert materials, kind  # Infinigen gave it a material
        assert not no_render, kind
        np.testing.assert_allclose(np.array([lo, hi])[:, :2], np.array(inside)[:, :2], atol=1e-3)
    np.testing.assert_allclose([res["floor"][0][2], res["floor"][1][2]], [0, 0], atol=1e-3)
    np.testing.assert_allclose([res["wall"][0][2], res["wall"][1][2]], [0, room.height], atol=1e-3)
    assert res["ceiling"][0][2] == pytest.approx(room.height, abs=1e-3)
    assert res["ceiling"][2] and not res["wall"][2]  # ceiling hidden in the viewport only


def test_room_build_blend_with_a_notch(tmp_path):
    """Infinigen builds the L: walls on the notch's sides (one with a door through it),
    floor and ceiling over the L only."""
    from real2proc.io.room import Opening

    pytest.importorskip("bpy")
    door = Opening(1, "door", "+x", 1.4, 2.2, 0.0, 2.0, position=0.5)
    room = _l_room(upright=np.eye(4), openings=[door])
    room.save(tmp_path)
    rays = {"notch_wall": [0.0, 1.2, 1.0], "notch_door": [0.0, 1.8, 1.0],
            "box_wall": [1.5, 0.0, 1.0], "in_notch": [1.0, 2.0, 1.0]}  # fmt: skip
    out = subprocess.run([sys.executable, "-c", BLEND_CHECK, str(tmp_path), json.dumps(rays)],
                         capture_output=True, text=True, check=False, timeout=600)  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(next(x for x in out.stdout.splitlines() if x.startswith('{"room"')))["room"]
    rays = res["rays"]
    assert rays["notch_wall"][0].endswith(".wall") and rays["notch_wall"][1] == pytest.approx(
        0.5, abs=1e-3
    )
    assert rays["notch_door"] is None  # through the door in the notch's wall
    assert rays["box_wall"][0].endswith(".wall") and rays["box_wall"][1] == pytest.approx(
        2.0, abs=1e-3
    )
    assert rays["in_notch"] is None  # the cut corner is outside: no box wall at x = 2 there
    for kind in ("floor", "ceiling"):
        lo, hi = np.array(res[kind][:2])
        np.testing.assert_allclose(lo[:2], room.lo, atol=1e-3)
        np.testing.assert_allclose(hi[:2], room.hi, atol=1e-3)


# ------------------------------------------------------------------ materials


def test_label_pixels_and_crops():
    from real2proc.room import materials as M

    room = _room(yaw=0.0, height_observed=True)
    room.walls[1].plane = [-1.0, 0.0, 0.0, -2.0]  # +x wall at x = 2, normal into the room
    h, w = 64, 64
    pts = np.zeros((1, h, w, 3))
    pts[0, :32, :, :] = [2.0, 0.0, 1.2]  # top half: the +x wall, mid-height
    pts[0, 32:, :, :] = [0.0, 0.0, 0.02]  # bottom half: floor
    objects = np.zeros((1, h, w), bool)
    objects[0, 40:, :8] = True  # an object on the floor
    labels = M.label_pixels(pts, objects, np.ones((1, h, w), bool), room, M.Config())
    assert (labels[0, :32] == M.LABELS["wall"]).all()
    assert (labels[0, 32:40] == M.LABELS["floor"]).all() and (labels[0, 40:, :8] == 0).all()

    images = np.zeros((1, h, w, 3), np.uint8)
    images[0, :32] = [200, 180, 160]
    images[0, 32:] = [90, 60, 30]
    cfg = M.Config(crop_px=24, per_frame=4)
    walls = M.surface_crops(images, labels, "wall", cfg)
    floors = M.surface_crops(images, labels, "floor", cfg)
    assert walls and all((c == [200, 180, 160]).all() for c in walls)
    assert floors and all((c == [90, 60, 30]).all() for c in floors)
    assert M.surface_crops(images, labels, "ceiling", cfg) == []


def test_choose_class_by_pattern_then_seed_by_colour():
    from real2proc.room import materials as M

    crop_feats = np.array([[1.0, 0.0, 0.0]])
    beige = M._linear(np.array([200, 180, 160]))
    # two smooth "plaster" seeds (pattern matches), one beige; a "tile" in the exact
    # colour but another pattern
    feats = np.array([[0.95, 0.31, 0.0], [0.9, 0.0, 0.43], [0.3, 0.95, 0.0]])
    colours = np.array([M._linear(np.array([128, 128, 128])), beige * 1.1, beige])
    classes = ["plaster", "plaster", "tile"]
    best, _, class_score = M.choose(crop_feats, beige, feats, colours, classes, M.Config())
    assert best == 1  # plaster (pattern), the beige seed (colour)
    assert class_score["plaster"] > class_score["tile"]
    chroma, light = M.colour_distance(beige, beige * 2)
    assert chroma == pytest.approx(0.0) and light == pytest.approx(np.log(2))


LIBRARY_CHECK = """
import json, sys
from pathlib import Path
import numpy as np, torch
from real2proc.room import materials as M

out = Path(sys.argv[1])
M.build_library(out, M.Config(seeds=1, render_size=32, render_samples=2), log=lambda *a: None)

class FakeDino:  # 3 numbers per image: no checkpoint needed
    device = "cpu"
    def __call__(self, x):
        return x.mean(dim=(2, 3))[:, None, :].repeat(1, 4, 1)

lib = M.Library(out, FakeDino())
crops = [np.full((32, 32, 3), 230, np.uint8)] * 2
m = lib.match(crops, M.features(crops, FakeDino()), "wall", "living-room", M.Config())
print(json.dumps({"entries": len(lib.entries), "candidates": lib.candidates["wall"],
                  "cached": (out / "features.npz").exists(), "match": m}))
"""


def test_material_library(tmp_path):
    pytest.importorskip("bpy")
    out = subprocess.run([sys.executable, "-c", LIBRARY_CHECK, str(tmp_path)], capture_output=True,
                         text=True, check=False, timeout=600)  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(next(x for x in out.stdout.splitlines() if x.startswith('{"entries"')))
    walls = res["candidates"]["living-room"]
    assert any(w.endswith("Plaster") for w in walls) and res["cached"]
    assert res["entries"] >= 5 and len(list(tmp_path.glob("*/*.png"))) == res["entries"]
    assert res["match"]["material"] in walls and res["match"]["seed"] == 0
