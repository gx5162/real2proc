"""The whole pipeline, video -> scene: geometry, instances, scale, inverse (with
--export), placement, assembly. Each stage is its own script (see the README); this
runs them in order and stops at the first failure.

    python scripts/run_pipeline.py kitchen.mp4 -o outputs/scenes/kitchen
    python scripts/run_pipeline.py kitchen.mp4 -o outputs/scenes/kitchen --known door=2.03
    python scripts/run_pipeline.py -o outputs/scenes/kitchen --from placement --force

Stages whose output exists are skipped, so a rerun picks up where it stopped. --from /
--to choose a range; --force reruns every stage in it. --known / --scale /
--camera-height go to run_scale.py. The video is needed for geometry and instances only.
"""

import argparse
import subprocess
import sys

from real2proc.pipeline import NAMES, STAGES, run


def main():
    stages = "\n".join(f"  {s.name:10s} {s.description}" for s in STAGES)
    ap = argparse.ArgumentParser(
        description=__doc__ + "\nstages:\n" + stages,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("video", nargs="?", help="the RGB video (geometry and instances stages)")
    ap.add_argument("-o", "--out", required=True, help="scene directory")
    ap.add_argument("--from", dest="first", default=NAMES[0], choices=NAMES)
    ap.add_argument("--to", dest="last", default=NAMES[-1], choices=NAMES)
    ap.add_argument("--force", action="store_true", help="rerun the chosen stages")
    ap.add_argument("--known", nargs="+", metavar="NAME=METRES", help="run_scale.py --known")
    ap.add_argument("--scale", type=float, help="run_scale.py --scale")
    ap.add_argument("--camera-height", type=float, help="run_scale.py --camera-height")
    ap.add_argument("--num-keyframes", type=int, help="run_geometry.py --num-keyframes")
    args = ap.parse_args()
    if NAMES.index(args.first) > NAMES.index(args.last):
        ap.error(f"--from {args.first} comes after --to {args.last}")
    try:
        run(args.video, args.out, args.first, args.last, args.force, known=args.known,
            scale=args.scale, camera_height=args.camera_height,
            num_keyframes=args.num_keyframes)  # fmt: skip
    except (ValueError, RuntimeError) as e:
        sys.exit(str(e))
    except subprocess.CalledProcessError as e:
        sys.exit(f"stage failed (exit {e.returncode}): {' '.join(e.cmd)}")


if __name__ == "__main__":
    main()
