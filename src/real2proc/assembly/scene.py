"""Stage E (assembly): one scene from stage C's params and stage D's placements.

    scene = compose(scene_dir)                  # scene.json + sim/<id>/ (no bpy)
    export_glb(scene_dir, scene)                # scene.glb, textured, for any viewer
    build_blend(scene_dir, scene)               # scene.blend: live Infinigen assets (bpy)

Everything is in the upright frame: metres, +z up, floor at z = 0.

- ``sim/<id>/``: each object's exported URDF (``run_inverse.py --export``) with stage
  D's stretch built in (``assembly.stretch``); its pose in the room is in scene.json.
- ``scene.glb``: those stretched meshes with their baked textures, posed, plus a floor;
  glTF is +y up, so the scene is turned from +z up on export.
- ``scene.blend``: every asset rebuilt from its params by Infinigen (procedural
  materials, editable), named ``obj_<id>_<generator>``, with a floor and a sun. Joints
  are set to 0 (closed), the state the URDF is exported and placed in.

With room.json (run_room.py), the room replaces the plain floor: Infinigen's walls,
floor and ceiling in scene.blend, inward-facing quads in scene.glb and static slabs in
``sim/room.urdf`` (``assembly.room``). Its doors and windows are holes in the walls,
filled with the stage C asset of that object, stretched to the opening (its stage D
placement is not used). A door or window that is in no wall is left out: a room door
standing loose in the room is never right (room.json says why it is in no wall).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from real2proc.io.instances import Instances
from real2proc.io.placements import Placements
from real2proc.io.programs import Programs
from real2proc.io.room import JSON_NAME as ROOM_JSON
from real2proc.io.room import OPENING_KINDS, Room
from real2proc.io.scene import Scene, SceneObject, SceneRoom

SIM_DIR = "sim"
Z_UP_TO_Y_UP = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
)


def compose(
    scene_dir: str | Path,
    write_sim: bool = True,
    log=print,
    room_seed: int = 0,
    wall_thickness: float = 0.2,
    skirting: bool = True,
) -> Scene:
    """scene.json contents from params.json + placements.json (+ instances.json for the
    label confidence, + room.json if there is one); with ``write_sim``, writes
    sim/<id>/ for every object and sim/room.urdf."""
    from real2proc.assembly.stretch import stretch_urdf

    scene_dir = Path(scene_dir)
    programs = Programs.load(scene_dir)
    placements = Placements.load(scene_dir)
    instances = Instances.load(scene_dir)
    out = Scene(placements.upright, placements.floor_known, [], dict(placements.skipped))
    room = None
    if (scene_dir / ROOM_JSON).exists():
        room = SceneRoom(Room.load(scene_dir), room_seed, wall_thickness, skirting)
    openings = {o.object_id: o for o in room.layout.openings} if room else {}

    # every placed object; a door or window in a wall goes in its opening instead
    assets = {pl.id: (pl.asset, pl.matrix, pl.info) for pl in placements.objects}
    for oid in openings:
        prog = programs.get(oid)
        if oid not in assets and prog is not None:
            urdf = scene_dir / "assets" / str(oid) / f"{prog.generator}.urdf"
            if urdf.is_file():
                assets[oid] = (str(urdf.relative_to(scene_dir)), None, {})
                out.skipped.pop(oid, None)
    rejected = room.layout.info.get("openings_rejected", {}) if room else {}
    for oid, (asset, matrix, info) in sorted(assets.items()):
        prog = programs.get(oid)
        if prog is None:
            out.skipped[oid] = "placed but not in params.json (rerun run_placement.py)"
            continue
        if room is not None and prog.generator in OPENING_KINDS and oid not in openings:
            why = rejected.get(str(oid), "not found in a wall")
            out.skipped[oid] = f"{prog.generator} in no wall, left out ({why})"
            log(f"  {oid:3d}  {prog.generator:14s} left out: in no wall ({why})")
            continue
        source = {
            "label_confidence": instances.objects[oid].confidence,
            "spread": prog.spread,
            "fit_inliers": info.get("inliers"),
            "fit_score": info.get("score"),
            "ambiguous": info.get("ambiguous"),
        }
        if oid in openings:
            from real2proc.assembly.room import opening_matrix
            from real2proc.placement.icp import load_urdf_mesh

            o = openings[oid]
            bounds = load_urdf_mesh(scene_dir / asset).bounds
            matrix = opening_matrix(room.layout, o, bounds, wall_thickness)
            source["opening"] = {"kind": o.kind, "side": o.side, "width": round(o.width, 4),
                                 "height": round(o.height, 4)}  # fmt: skip
        obj = SceneObject.from_matrix(matrix, id=oid, generator=prog.generator, seed=prog.seed,
                                      params=prog.params, source=source)  # fmt: skip
        if write_sim:
            sim_dir = scene_dir / SIM_DIR / str(oid)
            try:
                path = stretch_urdf(scene_dir / asset, sim_dir, obj.stretch)
            except (ValueError, OSError) as e:
                log(f"  {oid:3d}  {prog.generator:14s} sim export FAILED: {e}")
            else:
                obj.sim = str(path.relative_to(scene_dir))
        out.objects.append(obj)

    if room is not None:
        if write_sim:
            from real2proc.assembly.room import write_urdf

            path = write_urdf(room.layout, scene_dir / SIM_DIR / "room.urdf", wall_thickness)
            room.sim = str(path.relative_to(scene_dir))
        out.room = room
        outside = [o.id for o in out.objects if not room.layout.contains(o.pose[None, :3, 3])[0]
                   and o.id not in openings]  # fmt: skip
        if outside:
            log(f"  objects outside the room's walls: {outside}")
    return out


def floor_extent(scene_dir: Path, scene: Scene, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) xy corners of a floor under every object, ``margin`` metres wider."""
    from real2proc.placement.icp import load_urdf_mesh

    pts = []
    for o in scene.objects:
        if o.sim:
            pts.append(load_urdf_mesh(scene_dir / o.sim).bounds @ o.pose[:3, :3].T + o.pose[:3, 3])
    if not pts:
        return np.full(2, -margin), np.full(2, margin)
    pts = np.concatenate(pts)
    return pts[:, :2].min(0) - margin, pts[:, :2].max(0) + margin


def export_glb(scene_dir: str | Path, scene: Scene, floor_margin: float = 1.0) -> Path:
    """scene.glb from the sim/ meshes (textured), posed, plus the room (or a floor);
    +y up."""
    import trimesh

    from real2proc.placement.icp import urdf_visuals

    scene_dir = Path(scene_dir)
    out = trimesh.Scene()
    for o in scene.objects:
        if not o.sim:
            continue
        for k, (mesh_path, T) in enumerate(urdf_visuals(scene_dir / o.sim)):
            m = trimesh.load(mesh_path, process=False)
            for j, g in enumerate(m.geometry.values() if isinstance(m, trimesh.Scene) else [m]):
                if len(g.faces):
                    name = f"obj_{o.id}_{o.generator}_{k}_{j}"
                    out.add_geometry(
                        g, node_name=name, geom_name=name, transform=Z_UP_TO_Y_UP @ o.pose @ T
                    )
    if scene.room is not None:
        from real2proc.assembly.room import surfaces

        for name, quad in surfaces(scene.room.layout).items():
            out.add_geometry(quad, node_name=f"room_{name}", geom_name=f"room_{name}",
                             transform=Z_UP_TO_Y_UP)  # fmt: skip
    elif scene.floor_known:
        lo, hi = floor_extent(scene_dir, scene, floor_margin)
        floor = trimesh.creation.box(extents=[*(hi - lo), 0.02])
        floor.apply_translation([*(lo + hi) / 2, -0.01])
        floor.visual.face_colors = [180, 180, 180, 255]
        out.add_geometry(floor, node_name="floor", geom_name="floor", transform=Z_UP_TO_Y_UP)
    path = scene_dir / "scene.glb"
    out.export(path)
    return path


def build_blend(scene_dir: str | Path, scene: Scene, floor_margin: float = 1.0, log=print) -> Path:
    """scene.blend: every asset rebuilt by Infinigen from its params and placed (needs
    bpy; run in a fresh process: the factory-startup objects are removed)."""
    import time

    import bpy
    from infinigen.core.sim import kinematic_compiler
    from infinigen.core.util.math import FixedSeed
    from mathutils import Matrix

    from real2proc.procgen.build import build_asset
    from real2proc.procgen.generator import get_generator

    scene_dir = Path(scene_dir)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    root = bpy.data.collections.new("real2proc")
    bpy.context.scene.collection.children.link(root)

    for o in scene.objects:
        t0 = time.time()
        before = set(bpy.data.objects)
        try:
            with FixedSeed(o.seed):
                obj = build_asset(o.generator, o.params, seed=o.seed)
                # every joint to 0 (doors, lids and drawers closed), as in the exported
                # URDF that stage D fitted; the asset stays live and articulable. Static
                # furniture is a plain mesh with no joints: nothing to compile
                if not get_generator(o.generator).static:
                    kinematic_compiler.compile(obj)
        except Exception as e:  # noqa: BLE001 -- one failed build must not lose the others
            for x in set(bpy.data.objects) - before:  # no half-built asset left at the origin
                bpy.data.objects.remove(x, do_unlink=True)
            log(f"  {o.id:3d}  {o.generator:14s} build FAILED: {type(e).__name__}: {e}")
            continue
        keep = {obj, *obj.children_recursive}
        for helper in set(bpy.data.objects) - before - keep:  # factory leftovers
            helper.hide_render = helper.hide_viewport = True
        obj.matrix_world = Matrix(o.matrix().tolist()) @ obj.matrix_world
        obj.name = f"obj_{o.id}_{o.generator}"
        obj["real2proc"] = json.dumps({"id": o.id, "generator": o.generator, "seed": o.seed})
        for x in keep:
            for c in list(x.users_collection):
                c.objects.unlink(x)
            root.objects.link(x)
        log(f"  {o.id:3d}  {o.generator:14s} built ({time.time() - t0:.0f} s)")

    if scene.room is not None:
        from real2proc.assembly.room import build_blend as build_room

        t0 = time.time()
        r = scene.room
        build_room(r.layout, r.seed, r.wall_thickness, r.skirting)
        log(f"  room {r.layout.room_type} built ({time.time() - t0:.0f} s)")
    elif scene.floor_known:
        lo, hi = floor_extent(scene_dir, scene, floor_margin)
        mesh = bpy.data.meshes.new("floor")
        mesh.from_pydata(
            [(lo[0], lo[1], 0.0), (hi[0], lo[1], 0.0), (hi[0], hi[1], 0.0), (lo[0], hi[1], 0.0)],
            [],
            [(0, 1, 2, 3)],
        )
        root.objects.link(bpy.data.objects.new("floor", mesh))
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", type="SUN"))
    sun.rotation_euler = (0.6, 0.2, 0.8)
    root.objects.link(sun)

    path = scene_dir / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()))
    return path
