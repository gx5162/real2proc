"""The room (room.json) in each of assembly's outputs.

    surfaces(room)                   # floor, walls, ceiling as inward-facing quads (glb)
    write_urdf(room, path, t)        # static boxes of thickness t (sim/room.urdf)
    build_blend(room, seed, t)       # Infinigen walls, floor, ceiling, skirting (bpy)
    opening_matrix(room, o, b, t)    # where a door / window asset goes in its opening

Openings (doors and windows, ``room.openings``) are holes in the walls everywhere:
cut through Infinigen's walls, left out of the quads and the slabs.

Everything is in the scene frame (metres, +z up, floor at z = 0); the room's inside is
its outline (``room.outline()``: the box ``room.lo``..``room.hi`` minus its notches) in
its own frame (``room.pose()``) and 0..``room.height`` in z. Every wall of the outline
(``room.edges()``) is a wall here: ``wall_<side>`` for the box's, ``wall_notch<i>_<side>``
for a notch's.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from real2proc.io.room import Room

GRAY = {
    "floor": [150, 150, 150, 255],
    "wall": [215, 215, 210, 255],
    "ceiling": [235, 235, 235, 255],
}


def _quad(corners: np.ndarray):
    import trimesh

    return trimesh.Trimesh(np.asarray(corners, dtype=np.float64), [[0, 1, 2], [0, 2, 3]],
                           process=False)  # fmt: skip


def rectangles(poly) -> list[tuple[float, float, float, float]]:
    """A polygon with square corners (shapely, axis-aligned) as rectangles (x0, y0, x1,
    y1): the cells of the grid through its corners that lie inside it."""
    import shapely

    xy = np.asarray(poly.exterior.coords)
    xs, ys = np.unique(np.round(xy[:, 0], 9)), np.unique(np.round(xy[:, 1], 9))
    out = []
    for (x0, x1), (y0, y1) in itertools.product(itertools.pairwise(xs), itertools.pairwise(ys)):
        if poly.contains(shapely.Point((x0 + x1) / 2, (y0 + y1) / 2)):
            out.append((float(x0), float(y0), float(x1), float(y1)))
    return out


def wall_names(room: Room) -> list[tuple[str, object]]:
    """(name, edge) for every wall of the outline: ``wall_<side>`` for a box wall,
    ``wall_notch<i>_<side>`` for a notch's."""
    out, i = [], 0
    for e in room.edges():
        if e.box:
            out.append((f"wall_{e.side}", e))
        else:
            out.append((f"wall_notch{i}_{e.side}", e))
            i += 1
    return out


def wall_pieces(
    room: Room, side: str, lo: float, hi: float, position: float | None = None
) -> list[tuple]:
    """The wall on ``side`` (its face at ``position``; default the box wall's) between
    ``lo`` and ``hi`` along it, minus its openings: rectangles (a0, a1, z0, z1), along
    the wall and in z (0..height)."""
    pos = room.wall(side).position if position is None else position
    holes = [(o.start, o.end, o.bottom, o.top) for o in room.openings
             if o.side == side and abs(room.opening_position(o) - pos) < 1e-6]  # fmt: skip
    a_cuts = sorted(
        {float(lo), float(hi), *(float(np.clip(v, lo, hi)) for h in holes for v in h[:2])}
    )
    z_cuts = sorted(
        {0.0, room.height, *(float(np.clip(v, 0, room.height)) for h in holes for v in h[2:])}
    )
    pieces = []
    for a0, a1 in itertools.pairwise(a_cuts):
        column = []
        for z0, z1 in itertools.pairwise(z_cuts):
            a, z = (a0 + a1) / 2, (z0 + z1) / 2
            if any(h[0] < a < h[1] and h[2] < z < h[3] for h in holes):
                continue
            if column and abs(column[-1][3] - z0) < 1e-9:  # stack onto the cell below
                column[-1] = (a0, a1, column[-1][2], z1)
            else:
                column.append((a0, a1, z0, z1))
        pieces += column
    return [p for p in pieces if p[1] - p[0] > 1e-6 and p[3] - p[2] > 1e-6]


def _wall_quad(side: str, p: float, a0: float, a1: float, z0: float, z1: float):
    """Corners, room frame, of a piece of the wall on ``side`` with its face at ``p``,
    wound to face into the room."""
    return {
        "-x": [[p, a0, z0], [p, a1, z0], [p, a1, z1], [p, a0, z1]],
        "+x": [[p, a0, z0], [p, a0, z1], [p, a1, z1], [p, a1, z0]],
        "-y": [[a0, p, z0], [a0, p, z1], [a1, p, z1], [a1, p, z0]],
        "+y": [[a0, p, z0], [a1, p, z0], [a1, p, z1], [a0, p, z1]],
    }[side]


def surfaces(room: Room) -> dict:
    """name -> trimesh quads facing into the room, in the scene frame: ``floor``,
    ``ceiling`` and the walls (``wall_names``; ``wall_+x.1`` .. for the further pieces
    of a wall with openings). Viewers cull back faces, so from outside the room is
    see-through."""
    import shapely
    import trimesh

    h = room.height
    cells = rectangles(shapely.Polygon(room.outline()))
    quads = {
        "floor": [[[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]
                  for x0, y0, x1, y1 in cells],
        "ceiling": [[[x0, y0, h], [x0, y1, h], [x1, y1, h], [x1, y0, h]]
                    for x0, y0, x1, y1 in cells],
    }  # fmt: skip
    for name, e in wall_names(room):
        for i, piece in enumerate(wall_pieces(room, e.side, e.start, e.end, e.position)):
            quads[name + (f".{i}" if i else "")] = [_wall_quad(e.side, e.position, *piece)]
    out = {}
    for name, corners in quads.items():
        m = trimesh.util.concatenate([_quad(c) for c in corners])
        m.apply_transform(room.pose())
        m.visual.face_colors = GRAY[name.split("_")[0]]
        out[name] = m
    return out


def boxes(room: Room, thickness: float) -> dict:
    """name -> (size (3,), centre (3,)) in the room frame: slabs of ``thickness`` just
    outside the room's inside (floor below z = 0, walls past the outline, ceiling
    above); floor and ceiling are several slabs (``floor.1`` ..) for a room with
    notches, walls with openings several (``wall_+x.1`` ..) around the holes."""
    import shapely

    h, t = room.height, thickness
    out = {}
    grown = shapely.Polygon(room.outline()).buffer(t, join_style="mitre")
    for i, (x0, y0, x1, y1) in enumerate(rectangles(grown)):
        sfx = f".{i}" if i else ""
        size, c = [x1 - x0, y1 - y0, t], [(x0 + x1) / 2, (y0 + y1) / 2]
        out["floor" + sfx] = (size, [*c, -t / 2])
        out["ceiling" + sfx] = (size, [*c, h + t / 2])
    for name, e in wall_names(room):
        k, axis = room.along(e.side), "xy".index(e.side[1])
        across = e.position + (t / 2 if e.side[0] == "+" else -t / 2)
        # outer corners are filled; at a notch's inner corner the two walls meet
        lo = e.start - (t if e.convex[0] else 0.0)
        hi = e.end + (t if e.convex[1] else 0.0)
        for i, (a0, a1, z0, z1) in enumerate(wall_pieces(room, e.side, lo, hi, e.position)):
            size, centre = np.zeros(3), np.zeros(3)
            size[axis], size[k], size[2] = t, a1 - a0, z1 - z0
            centre[axis], centre[k], centre[2] = across, (a0 + a1) / 2, (z0 + z1) / 2
            out[name + (f".{i}" if i else "")] = (size.tolist(), centre.tolist())
    return out


def cutters(room: Room, thickness: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """(lo (3,), hi (3,)) boxes, room frame, through the wall at each opening: from 5 cm
    inside the room (through the skirting) to past the wall's outside. A door's starts
    1 mm above the floor, so the floor stays whole."""
    out = []
    for o in room.openings:
        axis, k = "xy".index(o.side[1]), room.along(o.side)
        pos = room.opening_position(o)
        across = (pos - 0.05, pos + thickness + 0.05) if o.side[0] == "+" else (
            pos - thickness - 0.05, pos + 0.05)  # fmt: skip
        lo, hi = np.zeros(3), np.zeros(3)
        lo[axis], hi[axis] = across
        lo[k], hi[k] = o.start, o.end
        lo[2], hi[2] = max(o.bottom, 0.001), o.top
        out.append((lo, hi))
    return out


def opening_matrix(room: Room, opening, bounds: np.ndarray, thickness: float) -> np.ndarray:
    """(4, 4) affine putting a door or window asset in its opening, scene frame.

    The assets (``door``, ``window``) stand on z = 0 with their thickness along x and
    their width along y. Their x is turned into the room, their width and height
    stretched to the opening's, and they are centred in it, halfway through the wall.
    ``bounds`` is the asset's (2, 3) bounding box."""
    lo, hi = np.asarray(bounds, dtype=np.float64)
    side = opening.side
    axis, k = "xy".index(side[1]), room.along(side)
    outward = 1.0 if side[0] == "+" else -1.0
    inward = np.zeros(2)
    inward[axis] = -outward
    R = np.eye(3)
    R[:2, 0] = inward
    R[:2, 1] = [-inward[1], inward[0]]  # z x inward: right-handed
    S = np.diag([1.0, opening.width / (hi[1] - lo[1]), opening.height / (hi[2] - lo[2])])
    anchor = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    centre = np.zeros(3)
    centre[axis] = room.opening_position(opening) + outward * thickness / 2
    centre[k] = (opening.start + opening.end) / 2
    centre[2] = opening.bottom
    A = room.pose()[:3, :3] @ R @ S
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = room.pose()[:3, :3] @ centre - A @ anchor
    return M


def write_urdf(room: Room, path: str | Path, thickness: float) -> Path:
    """A fixed URDF of the room's slabs, in the scene frame (its pose is identity)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rpy = f"0 0 {room.yaw:.6f}"
    parts = []
    for name, (size, centre) in boxes(room, thickness).items():
        xyz = " ".join(f"{v:.6f}" for v in room.pose()[:3, :3] @ np.asarray(centre))
        geom = f'<geometry><box size="{" ".join(f"{v:.6f}" for v in size)}" /></geometry>'
        origin = f'<origin xyz="{xyz}" rpy="{rpy}" />'
        parts.append(f'    <visual name="{name}">{origin}{geom}</visual>\n'
                     f'    <collision name="{name}">{origin}{geom}</collision>')  # fmt: skip
    path.write_text(
        '<?xml version="1.0"?>\n<robot name="room">\n  <link name="room">\n'
        + "\n".join(parts)
        + "\n  </link>\n</robot>\n"
    )
    return path


def build_blend(room: Room, seed: int, thickness: float, skirting: bool = True) -> list:
    """Infinigen's walls, floor and ceiling for the room (``PredefinedFloorPlanSolver``)
    with the materials room.json picked from the video, or else those
    ``generate_indoors`` gives a room of this type, with skirting
    boards along the floor and the ceiling, placed in the scene frame. Returns the new
    top-level objects. The walls are solid: their outside and the sides of every
    opening (Infinigen's exterior) have the wall's material. The ceiling, its skirting
    and the roof are hidden in the viewport, so the room can be seen into from above
    there; they still render."""
    import bmesh
    import bpy
    from infinigen.assets.objects.wall_decorations.skirting_board import make_skirting_board
    from infinigen.core import tags
    from infinigen.core.constraints.example_solver.room import decorate
    from infinigen.core.constraints.example_solver.room.predefined import (
        PredefinedFloorPlanSolver,
    )
    from infinigen.core.util import blender as butil
    from infinigen.core.util.math import FixedSeed
    from infinigen_examples.constraints import home as home_constraints
    from mathutils import Matrix

    from real2proc.room.materials import apply_material

    before = set(bpy.data.objects)
    with FixedSeed(seed):
        consgraph = home_constraints.home_room_constraints()
    constants = consgraph.constants
    constants.n_stories = 1
    constants.wall_thickness = thickness
    constants.wall_height = room.height + thickness  # the floor is raised half a wall
    PredefinedFloorPlanSolver(seed, consgraph, room.floor_plan(thickness)).solve()
    meshed = list(butil.get_collection("placeholders:room_meshes").objects)
    # openings: cut through the room's solid shell before it is split into surfaces
    holes = []
    for lo, hi in cutters(room, thickness):
        lo, hi = lo + [0, 0, thickness / 2], hi + [0, 0, thickness / 2]  # build frame
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)  # outward normals, as the boolean needs
        for v in bm.verts:
            v.co = [(lo[j] + hi[j]) / 2 + v.co[j] * (hi[j] - lo[j]) for j in range(3)]
        mesh = bpy.data.meshes.new("opening_cutter")
        bm.to_mesh(mesh)
        bm.free()
        holes.append(bpy.data.objects.new("opening_cutter", mesh))
        bpy.context.scene.collection.objects.link(holes[-1])
    _cut(meshed, holes)
    ceiling_skirting = []
    if skirting:
        shells = list(butil.get_collection("placeholders:room_shells").objects)
        with FixedSeed(seed):
            known = set(bpy.data.objects)
            make_skirting_board(constants, shells, tags.Subpart.SupportSurface)
            floor_skirting = [o for o in bpy.data.objects if o not in known]
            known = set(bpy.data.objects)
            make_skirting_board(constants, shells, tags.Subpart.Ceiling)
        ceiling_skirting = [o for o in bpy.data.objects if o not in known]
        _cut(floor_skirting + ceiling_skirting, holes, keep_height=True)  # not across a doorway
    for h in holes:
        bpy.data.objects.remove(h, do_unlink=True)
    split = decorate.split_rooms(meshed)
    # materials picked from the video (room.json); Infinigen's random pick otherwise
    default = {"wall": lambda objs: decorate.room_walls(objs, constants),
               "floor": decorate.room_floors, "ceiling": decorate.room_ceilings}  # fmt: skip
    for kind, fn in default.items():
        objs = list(split[kind].objects)
        chosen = room.materials.get(kind)
        with FixedSeed(seed):
            if chosen:
                apply_material(objs, kind, chosen["material"], chosen["seed"])
            else:
                fn(objs)

    M = room.pose()
    M[2, 3] = -thickness / 2
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.parent is None:
            o.matrix_world = Matrix(M.tolist()) @ o.matrix_world
    # the solver's untextured shells (placeholders:*)
    for c in bpy.data.collections:
        if c.name.startswith("placeholders:"):
            for o in c.objects:
                o.hide_viewport = o.hide_render = True
    # the walls' outside and the openings' sides, in the wall's material; the roof
    # apart, hidden in the viewport with the ceiling
    wall_mats = [m for o in split["wall"].objects for m in o.data.materials if m][:1]
    roofs = [_split_roof(o) for o in split["exterior"].objects if o.type == "MESH"]
    for o in [*split["exterior"].objects, *roofs]:
        if o.type == "MESH" and wall_mats:
            o.data.materials.clear()
            o.data.materials.append(wall_mats[0])
            for f in o.data.polygons:
                f.material_index = 0
    for o in [*split["ceiling"].objects, *ceiling_skirting, *roofs]:
        o.hide_viewport = True
    for o in [*split["wall"].objects, *split["ceiling"].objects]:
        for mat in getattr(o.data, "materials", []):
            if mat is not None:
                mat.use_backface_culling = True
    return [o for o in new if o.parent is None]


def _split_roof(o):
    """Move the upward faces at the top of a room's exterior (the roof) into a new
    object beside it, named ``<name>_roof``; returns it."""
    import bmesh

    top = max((v.co.z for v in o.data.vertices), default=0.0)
    roof = o.copy()
    roof.data = o.data.copy()
    roof.name = f"{o.name}_roof"
    for c in o.users_collection:
        c.objects.link(roof)
    for obj, keep_roof in ((o, False), (roof, True)):
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        is_roof = [
            f for f in bm.faces if f.normal.z > 0.9 and f.calc_center_median().z > top - 1e-3
        ]
        drop = is_roof if not keep_roof else [f for f in bm.faces if f not in set(is_roof)]
        bmesh.ops.delete(bm, geom=drop, context="FACES")
        bm.to_mesh(obj.data)
        bm.free()
    return roof


def _cut(objects: list, holes: list, keep_height: bool = False):
    """Boolean-subtract every hole object from every mesh object, in place. With
    ``keep_height``, faces reaching above or below the object's own height range are
    deleted after: on a thin open strip like a skirting board the boolean can leave
    the hole's sides behind, a box filling the doorway."""
    import bmesh
    import bpy

    for o in objects:
        if o.type != "MESH" or not holes:
            continue
        z = [v.co.z for v in o.data.vertices]
        zmin, zmax = (min(z), max(z)) if z else (0.0, 0.0)
        for h in holes:
            mod = o.modifiers.new("opening", "BOOLEAN")
            mod.operation, mod.object, mod.solver = "DIFFERENCE", h, "EXACT"
            with bpy.context.temp_override(object=o, active_object=o):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        if keep_height:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            tol = 1e-3
            stray = [f for f in bm.faces
                     if any(not zmin - tol <= v.co.z <= zmax + tol for v in f.verts)]  # fmt: skip
            bmesh.ops.delete(bm, geom=stray, context="FACES")
            bm.to_mesh(o.data)
            bm.free()
