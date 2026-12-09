"""Stage E: scene.json, stretching exported URDFs, the glb, run_assembly.py and the
pipeline runner on a hand-made scene; the .blend build (needs bpy / Infinigen) in a
subprocess."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from real2proc.assembly.stretch import stretch_inertia, stretch_urdf
from real2proc.io.scene import Scene, SceneObject
from real2proc.placement.icp import load_urdf_mesh

ROOT = Path(__file__).parents[1]


def _rigid(yaw, t):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = t
    return T


# ------------------------------------------------------------------ scene.json


def test_scene_object_from_matrix():
    pose = _rigid(0.7, [1.0, 2.0, 0.0])
    A = pose @ np.diag([1.5, 0.5, 2.0, 1.0])
    o = SceneObject.from_matrix(A, id=0, generator="box", seed=0, params={})
    np.testing.assert_allclose(o.pose, pose, atol=1e-12)
    np.testing.assert_allclose(o.stretch, [1.5, 0.5, 2.0])
    np.testing.assert_allclose(o.matrix(), A, atol=1e-12)
    with pytest.raises(ValueError, match="rigid"):
        SceneObject(0, "box", 0, {}, A, [1, 1, 1])
    with pytest.raises(ValueError, match="positive"):
        SceneObject(0, "box", 0, {}, pose, [1, 0, 1])


def test_scene_roundtrip(tmp_path):
    o = SceneObject(3, "box", 2, {"w": 0.5}, _rigid(1.0, [1, 0, 0]), [1, 2, 3], "sim/3/box.urdf",
                    {"fit_inliers": 0.8})  # fmt: skip
    Scene(np.eye(4), True, [o], {1: "why"}).save(tmp_path)
    back = Scene.load(tmp_path)
    assert back.skipped == {1: "why"} and back.get(3).params == {"w": 0.5}
    np.testing.assert_allclose(back.get(3).matrix(), o.matrix(), atol=1e-6)
    assert json.loads((tmp_path / "scene.json").read_text())["units"].startswith("metres")


# ------------------------------------------------------------------ stretch


def test_stretch_inertia_exact():
    box = trimesh.creation.box([1.0, 2.0, 3.0])
    S = np.array([1.5, 0.5, 2.0])
    big = box.copy()
    big.apply_scale(S)  # trimesh: density 1, so the mass grows with the volume
    np.testing.assert_allclose(stretch_inertia(box.moment_inertia, S), big.moment_inertia)


def _write_urdf(d: Path, rpy="0 0 0"):
    """A base box and a drawer on a prismatic joint along (1, 1, 0)/sqrt(2), with
    inertials; OBJ meshes with a material line and normals."""
    (d / "assets").mkdir(parents=True)
    for name, ext in (("base", [1.0, 2.0, 1.0]), ("drawer", [0.4, 0.4, 0.2])):
        m = trimesh.creation.box(ext)
        text = m.export(file_type="obj", include_normals=True)
        (d / f"assets/{name}.obj").write_text("mtllib x.mtl\n" + text)
    a = 1 / np.sqrt(2)
    inertia = 'ixx="1.0" ixy="0.0" ixz="0.0" iyy="2.0" iyz="0.0" izz="3.0"'
    (d / "obj.urdf").write_text(f"""<?xml version="1.0"?>
<robot name="object">
  <link name="base"><visual><geometry><mesh filename="assets/base.obj" /></geometry>
    <origin xyz="0 0 0.5" rpy="0 0 0" /></visual>
    <inertial><origin xyz="0 0 0.5" /><mass value="2.0" /><inertia {inertia} /></inertial></link>
  <joint name="slide" type="prismatic"><origin xyz="0.2 0.4 0.6" rpy="{rpy}" />
    <parent link="base" /><child link="drawer" /><axis xyz="{a} {a} 0" />
    <limit lower="0.0" upper="0.5" /></joint>
  <link name="drawer"><visual><geometry><mesh filename="assets/drawer.obj" /></geometry>
    </visual>
    <collision><geometry><mesh filename="assets/drawer.obj" /></geometry></collision></link>
</robot>
""")
    return d / "obj.urdf"


def test_stretch_urdf(tmp_path):
    src = _write_urdf(tmp_path / "src")
    S = np.array([2.0, 0.5, 1.5])
    out = stretch_urdf(src, tmp_path / "out", S)
    np.testing.assert_allclose(load_urdf_mesh(out).bounds, load_urdf_mesh(src).bounds * S)
    root = ET.parse(out).getroot()
    joint = root.find("joint")
    np.testing.assert_allclose([float(v) for v in joint.find("origin").get("xyz").split()],
                               [0.4, 0.2, 0.9])  # fmt: skip
    a = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    factor = np.linalg.norm(a * S)
    axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
    np.testing.assert_allclose(axis, a * S / factor)
    assert float(joint.find("limit").get("upper")) == pytest.approx(0.5 * factor)
    assert float(root.find("link/inertial/mass").get("value")) == pytest.approx(2.0 * 1.5)
    obj = (tmp_path / "out/assets/base.obj").read_text()
    assert obj.startswith("mtllib x.mtl") and "vn " in obj  # everything else kept
    assert json.loads((tmp_path / "out/stretch.json").read_text())["stretch"] == S.tolist()
    # the source is untouched
    np.testing.assert_allclose(load_urdf_mesh(src).bounds[1], [0.5, 1.0, 1.0])


def test_stretch_urdf_refuses_rotated_frames(tmp_path):
    src = _write_urdf(tmp_path / "src", rpy="0 0 0.3")
    with pytest.raises(ValueError, match="rotated"):
        stretch_urdf(src, tmp_path / "out", [2.0, 1.0, 1.0])


def test_stretched_urdf_loads_in_mujoco(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    out = stretch_urdf(_write_urdf(tmp_path / "src"), tmp_path / "out", [2.0, 0.5, 1.5])
    (tmp_path / "out/assets/x.mtl").write_text("")
    model = mujoco.MjModel.from_xml_path(str(out))
    assert model.njnt == 1


# ------------------------------------------------------------------ compose, glb, script


def _scene(d: Path, matrix: np.ndarray):
    """params.json, placements.json and instances.json for one placed box (URDF in
    assets/0/) and one object stage C skipped."""
    from real2proc.io.instances import Instances, KeyframeView, ObjectInstance
    from real2proc.io.placements import Placement, Placements
    from real2proc.io.programs import ObjectParams, Programs

    (d / "assets/0").mkdir(parents=True)
    trimesh.creation.box([1.0, 0.5, 0.4]).apply_translation([0, 0, 0.2]).export(
        d / "assets/0/box.obj"
    )
    (d / "assets/0/box.urdf").write_text(
        '<robot name="o"><link name="l"><visual><geometry>'
        '<mesh filename="box.obj" /></geometry></visual></link></robot>'
    )
    objs = [
        ObjectInstance(i, g, 0.9, {g: 1.0}, [g], 5, 0.9, [KeyframeView(0, 0.9, [0, 0, 1, 1], 0.1)])
        for i, g in enumerate(["box", "trash"])
    ]
    Instances([0], (4, 4), (4, 4), objs, np.zeros((2, 1, 4, 4), bool)).save(d)
    Programs("ckpt.pt", [ObjectParams(0, "box", {"w": 1.0}, seed=7, spread=0.5)],
             {1: "model was not trained on 'trash'"}).save(d)  # fmt: skip
    info = {"inliers": 0.9, "score": 0.01, "ambiguous": False}
    Placements(np.eye(4), True, [Placement(0, "box", "assets/0/box.urdf", matrix, info)],
               {1: "stage C: model was not trained on 'trash'"}).save(d)  # fmt: skip


def test_compose_and_glb(tmp_path):
    from real2proc.assembly.scene import Z_UP_TO_Y_UP, compose, export_glb

    pose = _rigid(np.pi / 2, [2.0, 1.0, 0.0])
    _scene(tmp_path, pose @ np.diag([2.0, 1.0, 0.5, 1.0]))
    scene = compose(tmp_path)
    (o,) = scene.objects
    assert o.seed == 7 and o.params == {"w": 1.0} and o.sim == "sim/0/box.urdf"
    assert o.source["label_confidence"] == 0.9 and o.source["fit_inliers"] == 0.9
    np.testing.assert_allclose(o.stretch, [2.0, 1.0, 0.5])
    assert "trash" in scene.skipped[1]
    # the sim model is stretched; posed, it is the placed box
    sim = load_urdf_mesh(tmp_path / o.sim)
    np.testing.assert_allclose(sim.bounds, [[-1.0, -0.25, 0.0], [1.0, 0.25, 0.2]], atol=1e-6)
    placed = sim.copy()
    placed.apply_transform(o.pose)
    np.testing.assert_allclose(placed.bounds, [[1.75, 0.0, 0.0], [2.25, 2.0, 0.2]], atol=1e-6)

    glb = trimesh.load(export_glb(tmp_path, scene, floor_margin=1.0))
    node = next(n for n in glb.graph.nodes_geometry if n.startswith("obj_0_box"))
    T, geom = glb.graph.get(node)
    box = glb.geometry[geom].copy()
    box.apply_transform(np.linalg.inv(Z_UP_TO_Y_UP) @ T)  # back to +z up
    np.testing.assert_allclose(box.bounds, placed.bounds, atol=1e-5)
    T, geom = glb.graph.get("floor")
    floor = glb.geometry[geom].copy()
    floor.apply_transform(np.linalg.inv(Z_UP_TO_Y_UP) @ T)
    np.testing.assert_allclose(floor.bounds[:, :2], [[0.75, -1.0], [3.25, 3.0]], atol=1e-6)
    assert floor.bounds[1, 2] == pytest.approx(0.0)  # top of the floor at z = 0


def test_run_assembly_script(tmp_path):
    _scene(tmp_path, _rigid(0.3, [0.0, 0.0, 0.0]))
    cmd = [sys.executable, str(ROOT / "scripts/run_assembly.py"), str(tmp_path), "--formats", "glb"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    scene = Scene.load(tmp_path)
    assert [o.id for o in scene.objects] == [0] and (tmp_path / "scene.glb").is_file()
    again = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert "skipping" in again.stdout
    bad = subprocess.run(cmd[:-1] + ["stl", "--force"], capture_output=True, text=True, check=False)
    assert bad.returncode != 0 and "unknown formats" in bad.stderr


def test_pipeline_stage_args(tmp_path):
    from real2proc.pipeline import NAMES, STAGES, stage_args

    assert NAMES == ["geometry", "instances", "scale", "room", "inverse", "placement", "assembly"]
    by = {s.name: s for s in STAGES}
    assert stage_args(by["geometry"], "v.mp4", tmp_path) == ["v.mp4", "-o", str(tmp_path)]
    assert stage_args(by["instances"], "v.mp4", tmp_path)[1:] == ["--video", "v.mp4"]
    args = stage_args(by["scale"], None, tmp_path, known=["door=2.0"], scale=1.5)
    assert args[1:] == ["--known", "door=2.0", "--scale", "1.5"]
    assert "--export" in stage_args(by["inverse"], None, tmp_path)
    with pytest.raises(ValueError, match="video"):
        stage_args(by["geometry"], None, tmp_path)


def test_pipeline_skips_done_stages(tmp_path):
    from real2proc.pipeline import run

    _scene(tmp_path, np.eye(4))
    calls = []
    for name in ("geometry.npz", "instances.json", "scale.json", "room.json", "params.json"):
        (tmp_path / name).touch()
    # everything up to placement exists: nothing runs, and the video is not needed
    run(None, tmp_path, last="placement", log=lambda *a, **k: calls.append(a[0]))
    assert all("skipping" in c for c in calls) and len(calls) == 6


# ------------------------------------------------------------------ .blend (bpy)


BLEND_CHECK = """
import json, sys, numpy as np
from pathlib import Path
import bpy
from real2proc.assembly.scene import build_blend
from real2proc.io.scene import Scene, SceneObject
from real2proc.procgen.build import build_asset, face_vertices, sample_params

d = Path(sys.argv[1])
params = sample_params("box", 3)
obj = build_asset("box", params, seed=0)
co, _ = face_vertices(obj)
bpy.data.objects.remove(obj, do_unlink=True)
pose = np.eye(4); pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]; pose[:3, 3] = [2, 1, 0]
o = SceneObject(0, "box", 0, params, pose, [1.5, 1.0, 0.5])
desk_params = sample_params("desk", 1)  # static furniture: a plain mesh, no joints
desk = build_asset("desk", desk_params, seed=0)
desk_co, _ = face_vertices(desk)
bpy.data.objects.remove(desk, do_unlink=True)
pose2 = np.eye(4); pose2[:3, 3] = [-2, 0, 0]
o2 = SceneObject(1, "desk", 0, desk_params, pose2, [1.0, 1.0, 1.0])
bad = SceneObject(2, "box", 0, params, np.eye(4), [1.0, 1.0, 1.0])
from infinigen.core.sim import kinematic_compiler
compile_ = kinematic_compiler.compile
calls = []
def flaky(obj):  # the 2nd compile (object 2, after it was built) fails
    calls.append(obj)
    if len(calls) == 2:
        raise RuntimeError("boom")
    return compile_(obj)
kinematic_compiler.compile = flaky
log = []
build_blend(d, Scene(np.eye(4), False, [o, o2, bad]), log=log.append)
bpy.ops.wm.open_mainfile(filepath=str((d / "scene.blend").resolve()))

def world_box(ob, co):
    got, _ = face_vertices(ob)
    mw = np.array(ob.matrix_world)
    got = got @ mw[:3, :3].T + mw[:3, 3]
    return [got.min(0).tolist(), got.max(0).tolist()]

ob = bpy.data.objects["obj_0_box"]
want = co @ o.matrix()[:3, :3].T + o.matrix()[:3, 3]
want2 = desk_co @ o2.matrix()[:3, :3].T + o2.matrix()[:3, 3]
print(json.dumps({"got": world_box(ob, co),
                  "want": [want.min(0).tolist(), want.max(0).tolist()],
                  "desk": world_box(bpy.data.objects["obj_1_desk"], desk_co),
                  "desk_want": [want2.min(0).tolist(), want2.max(0).tolist()],
                  "failed": [x for x in log if "FAILED" in x],
                  "stray_meshes": sorted(
                      x.name for x in bpy.data.objects
                      if x.type == "MESH" and not x.hide_viewport and not any(
                          x == r or x in r.children_recursive for r in
                          (bpy.data.objects["obj_0_box"], bpy.data.objects["obj_1_desk"]))),
                  "meta": json.loads(ob["real2proc"])}))
"""


def test_build_blend(tmp_path):
    pytest.importorskip("bpy")
    out = subprocess.run([sys.executable, "-c", BLEND_CHECK, str(tmp_path)], capture_output=True,
                         text=True, check=False, timeout=600)  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(next(x for x in out.stdout.splitlines() if x.startswith('{"got"')))
    np.testing.assert_allclose(res["got"], res["want"], atol=1e-4)
    assert res["meta"] == {"id": 0, "generator": "box", "seed": 0}
    np.testing.assert_allclose(res["desk"], res["desk_want"], atol=1e-4)  # static: built
    # a failed build leaves nothing behind (no half-built asset at the origin)
    assert len(res["failed"]) == 1 and "  2  box" in res["failed"][0]
    assert res["stray_meshes"] == []
