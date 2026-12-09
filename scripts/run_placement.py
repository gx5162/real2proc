"""Stage D (placement): put every predicted asset where its object is in the scan.

    python scripts/run_placement.py outputs/scenes/kitchen
    python scripts/run_placement.py outputs/scenes/kitchen --ply

Needs run_scale.py (scale and gravity in geometry.npz, floor in scale.json),
run_instances.py (object points) and run_inverse.py --export (assets/<id>/*.urdf).

Per object, in the upright frame (metres, +z up, floor at z = 0): an upright box
around its points gives a first yaw, position and size (placement/obb.py); the
asset's mesh is then fitted to the points by ICP from four quarter turns, solving for
yaw and position, with one scale for all three axes from the measured height, so the
asset keeps its proportions (placement/icp.py; icp.fit_scale in the config: none, or a
fitted per-axis stretch instead).

What each object stands on (placement/support.py): furniture is fitted first, on the
floor (its box reaches down to it, so its height is floor to top). Small items (boxes,
lamps, bins...) come next, lowest first: each stands on the top of the furniture (or
box) under it, the one closest to its lowest seen point, else on the floor, and slides
until it is wholly on that top. Boxes stack.

With room.json (run_room.py), every asset is then kept inside the walls
(placement/walls.py): guessed walls move out past objects' own points (room.json is
updated), yaws close to the room's axes are squared to them, assets sticking out are
slid back in, and wall furniture close to an observed wall is slid against it. Doors and
windows in openings are left to assembly. Writes <scene>/placements.json (format:
src/real2proc/io/placements.py).

--ply writes placed.ply: every placed asset (one colour per object) in the upright
frame, to open in MeshLab with points_upright.ply (run_scale.py --ply).

Settings come from configs/placement.yaml. Skips if placements.json exists, unless
--force.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from real2proc.geometry.scale import scene_upright
from real2proc.geometry.unproject import load_ply
from real2proc.io.instances import Instances
from real2proc.io.placements import JSON_NAME, Placement, Placements
from real2proc.io.programs import JSON_NAME as PROGRAMS_JSON
from real2proc.io.programs import Programs
from real2proc.io.room import JSON_NAME as ROOM_JSON
from real2proc.io.room import OPENING_KINDS, Room
from real2proc.placement import icp, support, walls
from real2proc.placement.obb import fit_box

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "placement.yaml"
MIN_POINTS = 50
ROOM_POINTS = 2000  # object points kept per object for the room step


def scene_frame(scene: Path) -> tuple[np.ndarray, bool]:
    """(world -> upright transform, whether the floor is known) from run_scale.py."""
    try:
        return scene_upright(scene)
    except FileNotFoundError as e:
        sys.exit(str(e))


def find_asset(scene: Path, object_id: int, generator: str) -> Path | None:
    """assets/<id>/<generator>.urdf from run_inverse.py --export, if it is there."""
    path = scene / "assets" / str(object_id) / f"{generator}.urdf"
    return path if path.is_file() else None


def write_ply(scene: Path, placements: Placements):
    import trimesh

    rng = np.random.default_rng(0)
    meshes = []
    for o in placements.objects:
        m = icp.load_urdf_mesh(scene / o.asset)
        m.apply_transform(o.matrix)
        m.visual.face_colors = np.append(rng.integers(40, 255, 3), 255)
        meshes.append(m)
    if meshes:
        trimesh.util.concatenate(meshes).export(scene / "placed.ply")
        print(f"wrote {scene / 'placed.ply'} (open with points_upright.ply)")


def move(o: Placement, new: np.ndarray):
    """Give a placement a new matrix, keeping its translation and yaw in step."""
    t = new @ np.linalg.inv(o.matrix) @ np.append(o.info["translation"], 1.0)
    o.matrix = new
    o.info["translation"] = [round(float(v), 5) for v in t[:3]]
    o.info["yaw_deg"] = round(float(np.degrees(np.arctan2(new[1, 0], new[0, 0]))) % 360, 3)


def keep_inside(room: Room, placed: list, items: list, cfg: walls.Config, log: list):
    """Room step (placement/walls.py) on these placements; appends to ``log``."""
    openings = {o.object_id for o in room.openings}
    done = walls.fit_inside(room, items, openings, cfg)
    for o in placed:
        if o.id in openings:
            log.append(f"  {o.id:2d}  {o.generator:13s} in an opening: left to assembly")
            continue
        r = done.get(o.id)
        if r is None or not r["info"]:
            continue
        move(o, r["matrix"])
        o.info["room"] = r["info"]
        i = r["info"]
        what = []
        if "snapped_deg" in i:
            what.append(f"turned {i['snapped_deg']:+.1f} deg to the walls")
        if "pushed_in" in i:
            what.append(f"moved inside by {i['pushed_in']:.2f} m")
        if "against_wall" in i:
            w = i["against_wall"]
            what.append(f"slid {w['moved']:.2f} m against the {w['side']} wall")
        if "too_big" in i:
            what.append(f"WARNING: longer than the room along {'/'.join(i['too_big'])}; left")
        log.append(f"  {o.id:2d}  {o.generator:13s} {'; '.join(what)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="scene directory (after run_inverse.py --export)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--ply", action="store_true", help="write placed.ply")
    ap.add_argument("--force", action="store_true", help="rerun even if placements.json exists")
    args = ap.parse_args()

    scene = Path(args.scene)
    if (scene / JSON_NAME).exists() and not args.force:
        print(f"{scene / JSON_NAME} exists; skipping (--force to rerun)")
        if args.ply:
            write_ply(scene, Placements.load(scene))
        return
    if not (scene / PROGRAMS_JSON).exists():
        sys.exit(f"{scene}: no {PROGRAMS_JSON}; run scripts/run_inverse.py --export first")
    cfg = yaml.safe_load(Path(args.config).read_text())
    box_cfg, icp_cfg = cfg["box"], icp.Config.from_dict(cfg["icp"])
    walls_cfg = walls.Config.from_dict(cfg.get("room", {}))
    sup_cfg = support.Config.from_dict(cfg.get("support", {}))

    T, floor_known = scene_frame(scene)
    if not floor_known:
        print("WARNING: no floor in scale.json; nothing is held on the floor")
    instances = Instances.load(scene)
    programs = Programs.load(scene)
    out = Placements(upright=T, floor_known=floor_known, objects=[])
    for oid, reason in programs.skipped.items():
        out.skipped[oid] = f"stage C: {reason}"
    room = Room.load(scene) if (scene / ROOM_JSON).exists() and walls_cfg.enabled else None
    rng = np.random.default_rng(0)

    # every object's points, first box and mesh
    entries = []
    for prog in programs.objects:
        obj = instances.objects[prog.id]
        asset = find_asset(scene, prog.id, prog.generator)
        if asset is None:
            out.skipped[prog.id] = "no asset (run run_inverse.py --export)"
            continue
        if not obj.points or obj.num_points < MIN_POINTS:
            out.skipped[prog.id] = f"too few points ({obj.num_points})"
            continue
        pts, _ = load_ply(scene / obj.points)
        pts = pts.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        try:
            box = fit_box(pts, floor_known, **box_cfg)
        except ValueError as e:
            out.skipped[prog.id] = str(e)
            continue
        entries.append((prog, asset, pts, box, icp.load_urdf_mesh(asset)))

    hulls: dict[int, np.ndarray] = {}

    def place(prog, asset, pts, box, mesh, on: str) -> tuple[Placement, walls.Item]:
        t0 = time.time()
        fit = icp.fit_asset(mesh, pts, box, icp_cfg)
        info = fit.to_dict()
        info["box"] = box.to_dict()
        info["support"] = on
        pl = Placement(prog.id, prog.generator, str(asset.relative_to(scene)), fit.matrix, info)
        hulls.setdefault(prog.id, np.asarray(mesh.convex_hull.vertices))
        keep = rng.choice(len(pts), min(len(pts), ROOM_POINTS), replace=False)
        item = walls.Item(prog.id, fit.matrix, hulls[prog.id], pts[keep], prog.generator)
        flag = "  AMBIGUOUS" if fit.ambiguous else ""
        print(f"  {prog.id:2d}  {prog.generator:13s} {box.num_points:6d}  "
              f"{info['yaw_deg']:5.0f}  {np.array2string(fit.scale, precision=2):20s} "
              f"{fit.inliers:6.0%}  {fit.score:.3f}  {fit.start}{flag:11s} {on:9s} "
              f"({time.time() - t0:.1f} s)", flush=True)  # fmt: skip
        return pl, item

    def placed_vertices(pl: Placement) -> np.ndarray:
        return hulls[pl.id] @ pl.matrix[:3, :3].T + pl.matrix[:3, 3]

    small = set(sup_cfg.small_generators) if sup_cfg.enabled else set()
    room_log: list[str] = []
    print("  id  generator      points  yaw   stretch (x, y, z)    inliers  score   start"
          "            stands on")  # fmt: skip

    # 1. furniture, on the floor (doors and windows as seen: assembly puts them in walls)
    first, items = [], []
    for prog, asset, pts, box, mesh in entries:
        if prog.generator in small:
            continue
        on = "seen"
        if prog.generator not in OPENING_KINDS and floor_known and sup_cfg.enabled:
            box, on = support.rest_on(box, 0.0), "floor"
        pl, item = place(prog, asset, pts, box, mesh, on)
        first.append(pl)
        items.append(item)
    if room is not None:
        keep_inside(room, first, items, walls_cfg, room_log)
    out.objects += first
    surfaces = [support.surface(pl.id, placed_vertices(pl), sup_cfg) for pl in first
                if pl.generator in sup_cfg.support_generators]  # fmt: skip

    # 2. small items, lowest first: on the surface under them, or the floor
    for prog, asset, pts, box, mesh in sorted(
        (e for e in entries if e[0].generator in small), key=lambda e: e[3].bottom
    ):
        s = support.choose(pts[:, :2], box.bottom, surfaces, sup_cfg) if floor_known else None
        base = s.height if s is not None else 0.0
        pl, item = place(prog, asset, pts, support.rest_on(box, base, sup_cfg.max_extend), mesh,
                         f"object {s.id}" if s is not None else "floor")  # fmt: skip
        if room is not None:
            keep_inside(room, [pl], [item], walls_cfg, room_log)
        if s is not None:
            shift = support.slide_onto(placed_vertices(pl), s, sup_cfg)
            if shift is None:  # larger than the surface: on the floor
                print(f"      {prog.id:2d} is larger than the top of object {s.id}: on the floor")
                floor_box = support.rest_on(box, 0.0, sup_cfg.max_extend)
                pl, item = place(prog, asset, pts, floor_box, mesh, "floor")
                if room is not None:
                    keep_inside(room, [pl], [item], walls_cfg, room_log)
                pl.info["support_note"] = f"larger than the top of object {s.id}"
            else:
                pl.info["support_id"] = s.id
                if np.any(np.abs(shift) > 1e-6):
                    M = pl.matrix.copy()
                    M[:2, 3] += shift
                    move(pl, M)
                    pl.info["slid_onto_support"] = round(float(np.linalg.norm(shift)), 4)
                    print(f"      {prog.id:2d} slid {np.linalg.norm(shift):.2f} m to be "
                          f"wholly on object {s.id}")  # fmt: skip
        out.objects.append(pl)
        if prog.generator in sup_cfg.support_generators:
            surfaces.append(support.surface(pl.id, placed_vertices(pl), sup_cfg))

    out.objects.sort(key=lambda o: o.id)
    for oid, reason in sorted(out.skipped.items()):
        print(f"  {oid:2d}  skipped: {reason}")
    if room_log:
        print("  id  generator      room step")
        print("\n".join(room_log))
    if room is not None and room.info.get("grown_by_placement"):
        room.save(scene)
        print(f"room: guessed walls moved out past objects' points: "
              f"{room.info['grown_by_placement']} (room.json)")  # fmt: skip
    out.save(scene)
    print(f"wrote {len(out.objects)} placements to {scene / JSON_NAME}")
    if args.ply:
        write_ply(scene, out)


if __name__ == "__main__":
    main()
