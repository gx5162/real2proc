"""Stage E (assembly): the whole scene from stage C's params and stage D's placements.

    python scripts/run_assembly.py outputs/scenes/kitchen
    python scripts/run_assembly.py outputs/scenes/kitchen --formats glb

Needs params.json + assets/ (run_inverse.py --export) and placements.json
(run_placement.py). Everything is in metres, +z up, floor at z = 0. Writes

- scene.json   the scene program: per object its generator, seed, params, pose and
               stretch, and how sure each stage was (src/real2proc/io/scene.py)
- sim/<id>/    each object's URDF with the stretch built in (pose in scene.json)
- scene.glb    textured meshes + the room, for any viewer (glTF: +y up)
- scene.blend  every asset rebuilt live by Infinigen, editable in Blender, in
               Infinigen's walls, floor and ceiling

The room comes from room.json (run_room.py); without it there is a plain floor.

Settings come from configs/assembly.yaml. Skips if scene.json exists, unless --force.
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

from real2proc.io.placements import JSON_NAME as PLACEMENTS_JSON
from real2proc.io.programs import JSON_NAME as PROGRAMS_JSON
from real2proc.io.scene import JSON_NAME

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "assembly.yaml"
FORMATS = ("glb", "blend")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="scene directory (after run_placement.py)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--formats", help=f"comma-separated, from {', '.join(FORMATS)}")
    ap.add_argument("--force", action="store_true", help="rerun even if scene.json exists")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    formats = args.formats.split(",") if args.formats is not None else cfg["formats"]
    formats = [f for f in formats if f]
    bad = set(formats) - set(FORMATS)
    if bad:
        sys.exit(f"unknown formats {sorted(bad)}; choose from {FORMATS}")

    scene_dir = Path(args.scene)
    if (scene_dir / JSON_NAME).exists() and not args.force:
        print(f"{scene_dir / JSON_NAME} exists; skipping (--force to rerun)")
        return
    for name, stage in ((PROGRAMS_JSON, "run_inverse.py --export"),
                        (PLACEMENTS_JSON, "run_placement.py")):  # fmt: skip
        if not (scene_dir / name).exists():
            sys.exit(f"{scene_dir}: no {name}; run scripts/{stage} first")

    from real2proc.assembly.scene import build_blend, compose, export_glb

    t0 = time.time()
    room_cfg = cfg.get("room", {})
    scene = compose(scene_dir, room_seed=room_cfg.get("seed", 0),
                    wall_thickness=room_cfg.get("wall_thickness", 0.2),
                    skirting=room_cfg.get("skirting", True))  # fmt: skip
    scene.save(scene_dir)
    print(f"wrote {scene_dir / JSON_NAME}: {len(scene.objects)} objects, "
          f"{sum(o.sim is not None for o in scene.objects)} in sim/ ({time.time() - t0:.1f} s)")  # fmt: skip
    for o in scene.objects:
        print(f"  {o.id:3d}  {o.generator:14s} stretch {o.stretch.round(2).tolist()}")
    for oid, reason in sorted(scene.skipped.items()):
        print(f"  {oid:3d}  skipped: {reason}")
    if scene.room is None:
        print("  no room.json: a plain floor instead of a room (run scripts/run_room.py)")
    else:
        r = scene.room.layout
        print(f"  room: {r.room_type}, {r.size[0]:.2f} x {r.size[1]:.2f} x {r.height:.2f} m")

    if "glb" in formats:
        t0 = time.time()
        path = export_glb(scene_dir, scene, cfg["floor_margin"])
        print(f"wrote {path} ({time.time() - t0:.1f} s)")
    if "blend" in formats:
        t0 = time.time()
        path = build_blend(scene_dir, scene, cfg["floor_margin"])
        print(f"wrote {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
