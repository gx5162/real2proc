"""Scale and gravity: metres per model unit and the up vector for stage A's geometry.

    python scripts/run_scale.py outputs/scenes/kitchen
    python scripts/run_scale.py outputs/scenes/kitchen --known door=2.10 --ply
    python scripts/run_scale.py outputs/scenes/kitchen --scale 1.48

The scale comes from, best first (real2proc.geometry.scale):

1. sizes you measured: --known <generator or object id>=<metres> (an object's height),
   --camera-height <metres> (how high you held the phone);
2. metric depth: MoGe-2 (geometry/metric_depth.py) on the keyframes in <scene>/frames,
   given VGGT's focal length, against VGGT's depth (needs a GPU; metric_depth in
   configs/scale.yaml);
3. standard sizes of stage B objects (doors, fridges), if run after run_instances.py.

All are listed in scale.json; one far from the result raises a warning. --scale sets
the scale outright (gravity is still estimated).

Fills ``scale`` and ``gravity`` in <scene>/geometry.npz (cameras, depth and stage B's
outputs stay in model units) and writes <scene>/scale.json: the floor plane, every
plane found and every scale guess with its source. --ply writes points_upright.ply, the
scene in metres with +z up and the floor at z = 0, to check the result in MeshLab.
Skips if scale.json exists, unless --force.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from real2proc.geometry import metric_depth
from real2proc.geometry.frames import load_frames
from real2proc.geometry.scale import (
    JSON_NAME,
    Config,
    estimate,
    parse_known,
    upright_transform,
)
from real2proc.geometry.unproject import point_cloud, save_ply
from real2proc.io.geometry import Geometry
from real2proc.io.instances import JSON_NAME as INSTANCES_JSON
from real2proc.io.instances import Instances

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "scale.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="scene directory from run_geometry.py (and run_instances.py)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--known", nargs="+", default=[], metavar="NAME=METRES",
                    help="measured heights, e.g. door=2.10 or 4=0.92 (object id)")  # fmt: skip
    ap.add_argument("--camera-height", type=float, help="how high you held the phone, metres")
    ap.add_argument("--scale", type=float, help="metres per model unit, if you know it")
    ap.add_argument("--ply", action="store_true", help="write points_upright.ply")
    ap.add_argument("--force", action="store_true", help="rerun even if scale.json exists")
    args = ap.parse_args()

    scene = Path(args.scene)
    if (scene / JSON_NAME).exists() and not args.force:
        print(f"{scene / JSON_NAME} exists; skipping (--force to rerun)")
        return
    cfg = Config.from_dict(yaml.safe_load(Path(args.config).read_text()))
    geom = Geometry.load(scene / "geometry.npz")
    instances = None
    if (scene / INSTANCES_JSON).exists():
        instances = Instances.load(scene)
    else:
        print(f"no {INSTANCES_JSON}: no object cues")
    ratios = None
    if cfg.metric_depth.enabled and args.scale is None:
        print(f"metric depth: {cfg.metric_depth.model} on {geom.num_frames} keyframes ...",
              flush=True)  # fmt: skip
        images = load_frames(scene / "frames", geom.frame_ids)
        depth = metric_depth.predict(images, geom.intrinsics, cfg.metric_depth)
        ratios = metric_depth.frame_ratios(geom.depth, geom.depth_conf, depth, cfg.metric_depth)
    try:
        known = parse_known(args.known)
        res = estimate(geom, cfg, scene, instances, known, args.camera_height, args.scale,
                       ratios)  # fmt: skip
    except ValueError as e:
        sys.exit(str(e))

    g = res.gravity
    kinds = ", ".join(k for _, k in g.planes) or "none"
    print(f"planes: {kinds}")
    print(f"gravity from {g.source}: up = {np.round(g.up, 3).tolist()} "
          f"({np.degrees(np.arccos(np.clip(g.up @ g.prior, -1, 1))):.1f} deg from the camera guess)")  # fmt: skip
    print("scale guesses (metres per unit):")
    for c in res.cues:
        s = f"{c.scale:.3f}" if c.scale else "  -  "
        m = f"{c.measured:.3f}" if c.measured else "  -  "
        flag = "used" if c.used else f"skipped: {c.note}"
        print(f"  {c.name:28s} {c.kind:8s} {m} units, {c.size:.2f} m -> {s}  {flag}")
    if res.scale is None:
        sys.exit(
            "no scale cue found (no metric depth, no measurable object); nothing written. Pass "
            "--known <generator or id>=<metres> or --scale <metres per unit>."
        )
    print(f"scale = {res.scale:.4f} m/unit ({res.source}); "
          f"median depth {res.unit * res.scale:.2f} m")  # fmt: skip
    for w in res.warnings(cfg.max_wall_tilt, cfg.max_disagreement):
        print(f"WARNING: {w}")

    info = json.dumps(res.to_dict(), indent=2) + "\n"
    replace(geom, scale=res.scale, gravity=g.up).save(scene / "geometry.npz")
    (scene / JSON_NAME).write_text(info)
    print(f"wrote scale and gravity to {scene / 'geometry.npz'}, details in {scene / JSON_NAME}")

    if args.ply:
        images = load_frames(scene / "frames", geom.frame_ids)
        pts, cols = point_cloud(geom, images, keep=cfg.conf_keep, stride=2, metric=False)
        T = upright_transform(g.up, g.floor_height, res.scale)
        save_ply(scene / "points_upright.ply", pts @ T[:3, :3].T + T[:3, 3], cols)
        print(f"wrote {scene / 'points_upright.ply'} (metres, +z up, floor at z = 0)")


if __name__ == "__main__":
    main()
