"""Stage D (placement): put every predicted asset where its object is in the scan.

    python scripts/run_placement.py outputs/scenes/kitchen
    python scripts/run_placement.py outputs/scenes/kitchen --ply

Needs run_scale.py (scale and gravity in geometry.npz, floor in scale.json),
run_instances.py (object points) and run_inverse.py --export (assets/<id>/*.urdf).

Per object, in the upright frame (metres, +z up, floor at z = 0): an upright box
around its points gives a first yaw, position and size (placement/obb.py); the
asset's mesh is then fitted to the points by ICP from four quarter turns, solving for
yaw, position and per-axis stretch (placement/icp.py). Objects standing on the floor
stay on it. Writes <scene>/placements.json (format: src/real2proc/io/placements.py).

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
from real2proc.placement import icp
from real2proc.placement.obb import fit_box

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "placement.yaml"
MIN_POINTS = 50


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

    T, floor_known = scene_frame(scene)
    if not floor_known:
        print("WARNING: no floor in scale.json; nothing is held on the floor")
    instances = Instances.load(scene)
    programs = Programs.load(scene)
    out = Placements(upright=T, floor_known=floor_known, objects=[])
    for oid, reason in programs.skipped.items():
        out.skipped[oid] = f"stage C: {reason}"

    print("  id  generator      points  yaw   stretch (x, y, z)    inliers  score   start")
    for prog in programs.objects:
        obj = instances.objects[prog.id]
        asset = find_asset(scene, prog.id, prog.generator)
        if asset is None:
            out.skipped[prog.id] = "no asset (run run_inverse.py --export)"
            continue
        if not obj.points or obj.num_points < MIN_POINTS:
            out.skipped[prog.id] = f"too few points ({obj.num_points})"
            continue
        t0 = time.time()
        pts, _ = load_ply(scene / obj.points)
        pts = pts.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        try:
            box = fit_box(pts, floor_known, **box_cfg)
        except ValueError as e:
            out.skipped[prog.id] = str(e)
            continue
        mesh = icp.load_urdf_mesh(asset)
        fit = icp.fit_asset(mesh, pts, box, icp_cfg)
        info = fit.to_dict()
        info["box"] = box.to_dict()
        out.objects.append(
            Placement(prog.id, prog.generator, str(asset.relative_to(scene)), fit.matrix, info)
        )
        flag = "  AMBIGUOUS" if fit.ambiguous else ""
        print(f"  {prog.id:2d}  {prog.generator:13s} {box.num_points:6d}  "
              f"{info['yaw_deg']:5.0f}  {np.array2string(fit.scale, precision=2):20s} "
              f"{fit.inliers:6.0%}  {fit.score:.3f}  {fit.start}{flag}  "
              f"({time.time() - t0:.1f} s)", flush=True)  # fmt: skip
    for oid, reason in sorted(out.skipped.items()):
        print(f"  {oid:2d}  skipped: {reason}")
    out.save(scene)
    print(f"wrote {len(out.objects)} placements to {scene / JSON_NAME}")
    if args.ply:
        write_ply(scene, out)


if __name__ == "__main__":
    main()
