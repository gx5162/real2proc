"""Stage B (instances): find, track and label objects with SAM 3, then build per-object
masks, crops and point clouds on top of stage A's geometry.

    python scripts/run_instances.py outputs/scenes/kitchen --video kitchen.mp4
    python scripts/run_instances.py outputs/scenes/kitchen --video kitchen.mp4 --stride 1

Needs <scene>/geometry.npz and <scene>/frames/ from scripts/run_geometry.py, run on
the same video. Writes into the scene directory

    instances.json   one record per object: generator, vote, keyframes, crops, points
    masks.npz        keyframe masks, aligned with geometry.npz
    crops/<id>/      RGBA crops from the full-resolution video (alpha = mask)
    points/<id>.ply  object point clouds

Prompts and settings come from configs/instances.yaml. Skips if instances.json exists,
unless --force.
"""

import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

from real2proc.geometry.frames import count_frames, load_frames, read_frames
from real2proc.geometry.vggt import mask_to_model, preprocess
from real2proc.instances.aggregate import Config, aggregate, write_result
from real2proc.instances.vocabulary import Vocabulary
from real2proc.io.geometry import Geometry
from real2proc.io.instances import JSON_NAME

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "instances.yaml"


def check_same_video(frames, keyframes, frame_ids):
    """Stage A's saved keyframes must match this video's frames after VGGT's resize."""
    _, model_frames = preprocess([frames[0], frames[-1]])
    for got, want, fid in zip(model_frames, keyframes[[0, -1]], frame_ids[[0, -1]]):
        diff = np.abs(got.astype(np.int16) - want.astype(np.int16)).mean()
        if diff > 8:
            sys.exit(
                f"frame {fid} of this video differs from the saved keyframe (mean diff "
                f"{diff:.1f}); was stage A run on a different video?"
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="scene directory from run_geometry.py")
    ap.add_argument("--video", required=True, help="the video stage A was run on")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device")
    ap.add_argument("--stride", type=int)
    ap.add_argument("--min-score", type=float)
    ap.add_argument("--force", action="store_true", help="rerun even if instances.json exists")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    sam_cfg = cfg["sam3"]
    for key in ("device", "stride", "min_score"):
        if getattr(args, key) is not None:
            sam_cfg[key] = getattr(args, key)
    agg_cfg = Config(
        **{f.name: cfg["aggregate"][f.name] for f in fields(Config) if f.name in cfg["aggregate"]}
    )
    vocab = Vocabulary.from_config(cfg)

    scene = Path(args.scene)
    if (scene / JSON_NAME).exists() and not args.force:
        print(f"{scene / JSON_NAME} exists; skipping (--force to rerun)")
        return
    geom = Geometry.load(scene / "geometry.npz")
    keyframes = load_frames(scene / "frames", geom.frame_ids)

    # SAM 3 runs on every stride-th frame plus every keyframe, in video order
    n = count_frames(args.video)
    if geom.frame_ids.max() >= n:
        sys.exit(f"keyframe {geom.frame_ids.max()} is past the end of {args.video} ({n} frames)")
    ids = sorted(set(range(0, n, sam_cfg["stride"])) | set(geom.frame_ids.tolist()))
    t0 = time.time()
    frames = read_frames(args.video, ids)
    by_id = dict(zip(ids, frames))
    check_same_video(
        [by_id[geom.frame_ids[0]], by_id[geom.frame_ids[-1]]], keyframes, geom.frame_ids
    )
    h, w = frames[0].shape[:2]
    print(f"{len(ids)} of {n} frames at {w}x{h}, {len(vocab.prompts)} prompts "
          f"({time.time() - t0:.1f} s)", flush=True)  # fmt: skip

    from real2proc.instances.sam3 import Sam3Tracker

    t0 = time.time()
    tracker = Sam3Tracker(sam_cfg["model"], sam_cfg["device"])
    print(f"loaded {sam_cfg['model']} ({time.time() - t0:.1f} s)", flush=True)
    t0 = time.time()
    tracks = tracker.track(
        frames, ids, vocab.prompts, keep_masks_for=geom.frame_ids, min_score=sam_cfg["min_score"]
    )
    print(f"SAM 3: {len(tracks.prompt)} tracks ({time.time() - t0:.1f} s)", flush=True)

    source = {int(f): by_id[int(f)] for f in geom.frame_ids}
    result = aggregate(tracks, geom, vocab, mask_to_model, keyframes, source, agg_cfg)
    write_result(scene, result)

    objs = result.instances.objects
    print(f"wrote {len(objs)} objects to {scene}")
    for o in objs:
        print(f"  {o.id:3d}  {o.generator:14s} conf {o.confidence:.2f}  score {o.max_score:.2f}  "
              f"{len(o.keyframes):3d} keyframes  {len(o.crops)} crops  {o.num_points:7d} points  "
              f"prompts {', '.join(o.prompts)}")  # fmt: skip
    for d in result.instances.dropped:
        print(f"  dropped a {d['generator']}: inside {d['inside']} {d['inside_id']} in "
              f"{d['frames_inside']:.0%} of the keyframes where both are seen")  # fmt: skip


if __name__ == "__main__":
    main()
