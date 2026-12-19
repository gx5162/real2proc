"""Room stage: the walls, height and type of the room around the scan.

    python scripts/run_room.py outputs/scenes/kitchen
    python scripts/run_room.py outputs/scenes/kitchen --ply

Needs run_scale.py (scale and gravity in geometry.npz, floor in scale.json) and
run_instances.py (object masks, removed before looking for walls).

In the upright frame (metres, +z up, floor at z = 0): walls are planes fitted to the
scan, snapped to a rectangle; sides the video never saw are closed just past everything
seen, and corners of the rectangle it found empty are cut out (an L-shaped room); the
ceiling is the scan's, or 2.6 m (room/layout.py). Every object found as a door or window
goes in its closest wall (seen or not), as wide and tall as its points
(room/openings.py).
The wall, floor and ceiling materials are Infinigen's (class, seed) that look most like
crops of those surfaces in the keyframes (room/materials.py; the library of renders is
built in data/room_materials/ on first use, about a minute). Writes <scene>/room.json
(format: src/real2proc/io/room.py), which assembly turns into Infinigen walls, floor
and ceiling.

--ply writes room.ply: the room's inside as a mesh, to open in MeshLab with
points_upright.ply (run_scale.py --ply).

Settings come from configs/room.yaml. Skips if room.json exists, unless --force.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from real2proc.geometry.scale import scene_upright
from real2proc.geometry.unproject import confidence_mask, load_ply, unproject_depth
from real2proc.io.geometry import Geometry
from real2proc.io.instances import JSON_NAME as INSTANCES_JSON
from real2proc.io.instances import Instances
from real2proc.io.room import JSON_NAME, Room
from real2proc.room import layout, materials, openings

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "room.yaml"


def scan_points(scene: Path, T: np.ndarray, cfg: layout.Config):
    """Upright (structure points, {object id: its points}, camera centres): confident
    pixels outside every object mask, and every object's own point cloud."""
    geom = Geometry.load(scene / "geometry.npz")
    instances = Instances.load(scene)
    keep = confidence_mask(geom, cfg.conf_keep) & ~instances.masks.any(axis=0)
    pts = unproject_depth(geom.depth, geom.intrinsics, geom.extrinsics)[keep]
    if len(pts) > cfg.max_points:
        rng = np.random.default_rng(cfg.seed)
        pts = pts[rng.choice(len(pts), cfg.max_points, replace=False)]
    objects = {o.id: up(load_ply(scene / o.points)[0], T) for o in instances.objects if o.points}
    return up(pts, T), objects, up(geom.camera_centers(), T)


def up(x: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]


def find_openings(scene: Path, room, objects: dict, cfg: openings.Config):
    """Doors and windows among the stage B objects, each in its closest wall; and
    {object id: why not} for any that could not be."""
    found, rejected = [], {}
    for o in Instances.load(scene).objects:
        if o.generator not in openings.KINDS:
            continue
        pts = objects.get(o.id, np.zeros((0, 3)))
        opening, why = openings.locate(room, o.id, o.generator, pts, cfg, len(o.keyframes))
        if opening is None:
            rejected[o.id] = f"{o.generator}: {why}"
        else:
            found.append(opening)
    return found, rejected


def write_ply(scene: Path, room: Room):
    import trimesh

    from real2proc.assembly.room import surfaces

    # floor, walls (with their openings) and ceiling, facing inwards: seen from outside,
    # the room is see-through
    trimesh.util.concatenate(list(surfaces(room).values())).export(scene / "room.ply")
    print(f"wrote {scene / 'room.ply'} (open with points_upright.ply)")


def find_materials(scene: Path, room, cfg: layout.Config, mcfg: materials.Config):
    """{surface: picked material or None} and {surface: why not}: crops of the
    keyframes' floor, walls and ceiling matched against the material library (built
    on first use)."""
    import torch
    from PIL import Image

    from real2proc.inverse.dino import Dino

    geom = Geometry.load(scene / "geometry.npz")
    instances = Instances.load(scene)
    h, w = geom.image_size
    images = np.stack([np.asarray(Image.open(scene / "frames" / f"{int(f):06d}.png")
                                  .convert("RGB").resize((w, h))) for f in geom.frame_ids])  # fmt: skip
    pts = unproject_depth(geom.depth, geom.intrinsics, geom.extrinsics).astype(np.float64)
    pts = pts @ room.upright[:3, :3].T + room.upright[:3, 3]
    labels = materials.label_pixels(pts, instances.masks.any(axis=0),
                                    confidence_mask(geom, cfg.conf_keep), room, mcfg)  # fmt: skip
    library = Path(mcfg.library)
    if not library.is_absolute():  # relative to the repository, like the configs
        library = Path(__file__).resolve().parents[1] / library
    if not (library / "index.json").exists():
        print(f"building the room material library in {library} (once) ...", flush=True)
        materials.build_library(library, mcfg)
    device = mcfg.device if torch.cuda.is_available() else "cpu"
    dino = Dino(device)
    lib = materials.Library(library, dino)
    picked, why = {}, {}
    for kind in materials.KINDS:
        crops = materials.surface_crops(images, labels, kind, mcfg)
        if len(crops) < mcfg.min_crops:
            why[kind] = f"{len(crops)} clean crops of the {kind} (need {mcfg.min_crops})"
            continue
        feats = materials.features(crops, dino)
        picked[kind] = lib.match(crops, feats, kind, room.room_type, mcfg)
    return picked, why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="scene directory (after run_scale.py)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--ply", action="store_true", help="write room.ply")
    ap.add_argument("--force", action="store_true", help="rerun even if room.json exists")
    ap.add_argument("--no-materials", action="store_true",
                    help="leave the materials to Infinigen (no library, no DINOv2)")  # fmt: skip
    args = ap.parse_args()

    scene = Path(args.scene)
    if (scene / JSON_NAME).exists() and not args.force:
        print(f"{scene / JSON_NAME} exists; skipping (--force to rerun)")
        if args.ply:
            write_ply(scene, Room.load(scene))
        return
    if not (scene / INSTANCES_JSON).exists():
        sys.exit(f"{scene}: no {INSTANCES_JSON}; run scripts/run_instances.py first")
    try:
        T, floor_known = scene_upright(scene)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if not floor_known:
        print("WARNING: no floor in scale.json; the room's floor is a guess")
    settings = yaml.safe_load(Path(args.config).read_text())
    open_cfg = openings.Config.from_dict(settings.pop("openings", {}))
    mat_cfg = materials.Config.from_dict(settings.pop("materials", {}))
    if args.no_materials:
        mat_cfg.enabled = False
    cfg = layout.Config.from_dict(settings)

    points, objects, cameras = scan_points(scene, T, cfg)
    generators = [o.generator for o in Instances.load(scene).objects]
    all_objects = np.concatenate([np.zeros((0, 3)), *objects.values()])
    room = layout.estimate(points, all_objects, cameras, generators, T, cfg)
    room.openings, rejected = find_openings(scene, room, objects, open_cfg)
    room.info["openings_rejected"] = {str(k): v for k, v in sorted(rejected.items())}
    if mat_cfg.enabled:
        room.materials, no_material = find_materials(scene, room, cfg, mat_cfg)
        room.info["materials_missing"] = no_material
    room.save(scene)

    print(f"room: {room.room_type}, {room.size[0]:.2f} x {room.size[1]:.2f} m, "
          f"height {room.height:.2f} m ({'ceiling' if room.height_observed else 'guessed'}), "
          f"yaw {np.degrees(room.yaw):.1f} deg (from {room.info['yaw_source']})")  # fmt: skip
    for w in room.walls:
        how = (f"seen: {w.num_points} points, leaning {w.tilt_deg:.0f} deg" if w.observed
               else "not seen: closed past the scan")  # fmt: skip
        print(f"  wall {w.side}  at {w.position:6.2f} m  {how}")
    for n in room.notches:
        lo, hi = room.notch_box(n)
        print(f"  corner {n.corner} cut out: {hi[0] - lo[0]:.2f} x {hi[1] - lo[1]:.2f} m "
              "(not seen: walls just past the scan)")  # fmt: skip
    for o in room.openings:
        wall = o.side if room.edge_of(o) is None or room.edge_of(o).box else f"{o.side} of a notch"
        print(f"  {o.kind} (object {o.object_id}) in wall {wall}: {o.width:.2f} m wide, "
              f"{o.bottom:.2f}-{o.top:.2f} m high, from {o.num_views} keyframes")  # fmt: skip
    for oid, why in sorted(rejected.items()):
        print(f"  object {oid} is not a door / window in a wall: {why}")
    for kind, m in room.materials.items():
        nxt = m["next_class"]
        alt = (f"; next class {nxt['material'].rsplit('.', 1)[1]} {nxt['class_cosine']:.2f}"
               if nxt else "")  # fmt: skip
        print(f"  {kind:7s} material {m['material'].rsplit('.', 1)[1]} seed {m['seed']}: "
              f"feature match {m['class_cosine']:.2f} from {m['num_crops']} crops{alt}")  # fmt: skip
    for kind, why in room.info.get("materials_missing", {}).items():
        print(f"  {kind:7s} material left to Infinigen: {why}")
    print(f"wrote {scene / JSON_NAME}")
    if args.ply:
        write_ply(scene, room)


if __name__ == "__main__":
    main()
