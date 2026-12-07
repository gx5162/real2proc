"""Stage A (geometry): RGB video -> keyframes + cameras + depth, with VGGT-1B.

    python scripts/run_geometry.py video.mp4 -o outputs/scenes/kitchen
    python scripts/run_geometry.py video.mp4 -o outputs/scenes/kitchen --num-keyframes 32 --ply

Writes
    <out>/frames/<frame_id>.png   keyframes at the model's resolution
    <out>/geometry.npz            cameras, depth, confidence (real2proc.io.geometry)
    <out>/points.ply              fused point cloud (with --ply)

Defaults come from configs/geometry.yaml; command-line flags override them. Skips the
model if geometry.npz exists, unless --force (with --ply it still writes the cloud).
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

from real2proc.geometry.frames import load_frames, save_frames, select_keyframes
from real2proc.geometry.unproject import point_cloud, save_ply
from real2proc.io.geometry import Geometry

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "geometry.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True, help="scene output directory")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--checkpoint")
    ap.add_argument("--device")
    ap.add_argument("--num-keyframes", type=int)
    ap.add_argument("--ply", action="store_true", help="also write points.ply")
    ap.add_argument("--force", action="store_true", help="rerun even if geometry.npz exists")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for key in ("checkpoint", "device", "num_keyframes"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    out = Path(args.out)
    geom_path, frames_dir = out / "geometry.npz", out / "frames"

    if geom_path.exists() and not args.force:
        print(f"{geom_path} exists; skipping the model (--force to rerun)")
        geom = Geometry.load(geom_path)
        frames = load_frames(frames_dir, geom.frame_ids) if args.ply else None
    else:
        if not Path(args.video).is_file():
            sys.exit(f"no such video: {args.video}")
        from real2proc.geometry.vggt import VGGT

        t0 = time.time()
        ids, images = select_keyframes(args.video, cfg["num_keyframes"])
        print(f"{len(ids)} keyframes of {images[0].shape[1]}x{images[0].shape[0]} "
              f"({time.time() - t0:.1f} s)", flush=True)  # fmt: skip
        if images[0].shape[0] > images[0].shape[1]:
            print("WARNING: portrait video; VGGT keeps only its middle square, so the "
                  "floor and ceiling are mostly cut off. Film in landscape (README, "
                  "'Filming').", flush=True)  # fmt: skip

        t0 = time.time()
        model = VGGT(cfg["checkpoint"], cfg["device"])
        print(f"loaded {cfg['checkpoint']} ({time.time() - t0:.1f} s)", flush=True)

        t0 = time.time()
        geom, frames = model.predict(ids, images)
        h, w = geom.image_size
        print(f"predicted cameras + depth at {w}x{h} ({time.time() - t0:.1f} s)", flush=True)

        save_frames(frames_dir, geom.frame_ids, frames)
        geom.save(geom_path)
        print(f"wrote {geom_path} and {len(ids)} frames in {frames_dir}")

    if args.ply:
        pts, colors = point_cloud(geom, frames, keep=cfg["ply_keep"], stride=cfg["ply_stride"])
        save_ply(out / "points.ply", pts, colors)
        print(f"wrote {out / 'points.ply'} ({len(pts):,} points)")


if __name__ == "__main__":
    main()
