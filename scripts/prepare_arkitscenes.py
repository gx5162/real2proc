"""ARKitScenes raw videos -> pipeline inputs + ground truth for scripts/eval_arkitscenes.py.

    python scripts/prepare_arkitscenes.py data/arkitscenes/raw -o data/arkitscenes/scenes
    python scripts/prepare_arkitscenes.py data/arkitscenes/raw --video-id 42898849

Input: Apple's download_data.py output (github.com/apple/ARKitScenes, see training.md),
with the raw assets ``mov annotation lowres_wide.traj`` (``mesh`` is optional) and
``metadata.csv``. Per video it writes ``<out>/<video_id>/``:

    video.mp4   upright (rotated by metadata.csv's sky_direction: the raw frames are in
                sensor orientation, and only some files carry a rotation tag), the long
                side resized to --long-side, every n-th frame for --fps
    gt.json     video_id, fps, start (ARKit time of the first frame: the trajectory's
                first timestamp; eval searches the exact offset), boxes (obbAligned,
                metres, z up), sky_direction
    traj.txt    the ARKit camera path (copy of lowres_wide.traj)

Then run the pipeline on video.mp4 (scripts/run_pipeline.py) and evaluate.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

from real2proc.eval.arkitscenes import annotation_boxes, read_traj, rotate_upright


def find_video_dir(raw: Path, video_id: str) -> Path:
    for split in ("Validation", "Training"):
        d = raw / split / video_id
        if d.is_dir():
            return d
    raise FileNotFoundError(f"no folder for video {video_id} under {raw}/{{Validation,Training}}")


def prepare(raw: Path, video_id: str, out: Path, fps: float, long_side: int, sky: str) -> dict:
    import cv2

    src = find_video_dir(raw, video_id)
    mov, ann, traj = (
        src / f"{video_id}.mov",
        src / f"{video_id}_3dod_annotation.json",
        src / "lowres_wide.traj",
    )
    for p in (mov, ann, traj):
        if not p.is_file():
            raise FileNotFoundError(
                f"{p} missing: download the raw assets mov annotation lowres_wide.traj"
            )
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(mov))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {mov} (HEVC): use an OpenCV build with FFmpeg")
    cap.set(
        cv2.CAP_PROP_ORIENTATION_AUTO, 0
    )  # raw sensor frames; sky_direction says how to turn them
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(src_fps / fps))
    writer, n_in, n_out, size = None, 0, 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n_in % stride == 0:
            frame = rotate_upright(frame, sky)
            if size is None:
                h, w = frame.shape[:2]
                f = long_side / max(h, w)
                size = (int(round(w * f / 2) * 2), int(round(h * f / 2) * 2))
                writer = cv2.VideoWriter(
                    str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), src_fps / stride, size
                )
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
            n_out += 1
        n_in += 1
    cap.release()
    if writer is None:
        raise RuntimeError(f"{mov}: no frames decoded")
    writer.release()

    shutil.copyfile(traj, out / "traj.txt")
    times, _ = read_traj(traj)
    boxes = annotation_boxes(ann)
    meta = {
        "video_id": video_id,
        "source": str(src),
        "sky_direction": sky,
        "fps": src_fps / stride,
        "source_fps": src_fps,
        "frames": n_out,
        "size_wh": list(size),
        "start": float(times[0]),
        "boxes": [b.to_dict() for b in boxes],
    }
    (out / "gt.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("raw", type=Path, help="download_data.py's raw folder (holds metadata.csv)")
    ap.add_argument("-o", "--out", type=Path, default=Path("data/arkitscenes/scenes"))
    ap.add_argument(
        "--video-id", nargs="+", default=None, help="default: every video folder in RAW"
    )
    ap.add_argument("--fps", type=float, default=30, help="frame rate of video.mp4 (source: 60)")
    ap.add_argument("--long-side", type=int, default=1280, help="pixels (source: 1920)")
    ap.add_argument("--force", action="store_true", help="redo videos already prepared")
    args = ap.parse_args()

    with open(args.raw / "metadata.csv") as f:
        sky = {r["video_id"]: r["sky_direction"] for r in csv.DictReader(f)}
    ids = args.video_id or sorted(
        p.name for s in ("Validation", "Training") for p in (args.raw / s).glob("*") if p.is_dir()
    )
    for vid in ids:
        out = args.out / vid
        if (out / "gt.json").is_file() and not args.force:
            print(f"{vid}: {out} exists, skipping (--force to redo)")
            continue
        if vid not in sky:
            raise SystemExit(f"{vid} not in {args.raw / 'metadata.csv'}")
        meta = prepare(args.raw, vid, out, args.fps, args.long_side, sky[vid])
        labels = {}
        for b in meta["boxes"]:
            labels[b["label"]] = labels.get(b["label"], 0) + 1
        print(f"{vid}: {meta['frames']} frames {meta['size_wh'][0]}x{meta['size_wh'][1]} at {meta['fps']:g} fps, "
              f"sky {meta['sky_direction']}, {len(meta['boxes'])} boxes {labels} -> {out}")  # fmt: skip


if __name__ == "__main__":
    main()
