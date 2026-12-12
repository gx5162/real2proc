"""Evaluate pipeline outputs against ARKitScenes ground truth (real2proc.eval.arkitscenes):
alignment and scale error, then detection and placement of furniture by 3D box IoU.

    python scripts/eval_arkitscenes.py outputs/scenes/arkit_42898849 outputs/scenes/arkit_47331651 \\
        --gt data/arkitscenes/scenes -o outputs/eval/arkitscenes
    python scripts/eval_arkitscenes.py --summary-only -o outputs/eval/arkitscenes

A scene directory is a run_pipeline.py output for <gt>/<video_id>/video.mp4 (from
scripts/prepare_arkitscenes.py), named <video_id> or arkit_<video_id>. It needs
geometry.npz and placements.json (stages A-D). Writes OUT/scenes/<scene>.json, then
OUT/summary.json and OUT/summary.md over every scene in OUT/scenes.

Rows of the summary:
- aligned: our frame fitted to ARKit's with a scale (our scale error removed, reported
  separately); metric: rotation + translation only, our metric scale as it is.
- asset: box of the placed asset (stage D); points: box of the object's points (stage
  B/D's first guess, before fitting an asset).
- recall: matched / ground-truth boxes of supported classes; "seen": only those visible
  in at least one keyframe. Precision: matched / predictions of supported generators.
- errors are means over matches: IoU, centre (m), size (mean relative error of height
  and sorted footprint sides), yaw (deg, modulo 90: boxes carry no front).
"""

import argparse
import json
import re
import sys
from pathlib import Path

from real2proc.eval.arkitscenes import EvalConfig, evaluate_scene, load_ground_truth, summarize

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval_arkitscenes.yaml"


def video_id(scene_dir: Path) -> str:
    m = re.fullmatch(r"(?:arkit_)?(\d+)", scene_dir.name)
    if not m:
        raise SystemExit(f"{scene_dir}: name it <video_id> or arkit_<video_id>")
    return m.group(1)


def fmt(v, spec=".2f"):
    return "-" if v is None else format(v, spec)


def write_summary(out: Path, cfg: EvalConfig):
    results = [json.loads(p.read_text()) for p in sorted((out / "scenes").glob("*.json"))]
    if not results:
        raise SystemExit(f"no scene results in {out / 'scenes'}")
    s = summarize(results, cfg)
    (out / "summary.json").write_text(json.dumps(s, indent=1))

    md = [
        "# ARKitScenes evaluation",
        "",
        f"{len(results)} scenes: " + ", ".join(r["scene"] for r in results),
        "",
    ]
    md += ["## Alignment (our cameras vs ARKit's)", "",
           "| scene | scale (ARKit m / our m) | scale error | gravity error (deg) | camera RMSE aligned (m) | camera RMSE metric (m) | time offset (s) |",
           "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, a in s["alignment"].items():
        md.append(f"| {name} | {a['scale']:.3f} | {100 * a['scale_error']:.1f}% | {a['tilt_deg']:.1f} | "
                  f"{a['camera_rmse_m']:.3f} | {a['camera_rmse_metric_m']:.3f} | {a['time_offset_s']:+.2f} |")  # fmt: skip
    md += ["", "## Detection and placement, all supported classes", "",
           "| boxes | IoU ≥ | recall | recall (seen) | precision | matched / GT / pred | mean IoU | centre err (m) | size err | yaw err (deg) |",
           "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, rows in s.items():
        if key == "alignment":
            continue
        variant, th = key.split("@")
        a = rows["ALL"]
        md.append(f"| {variant} | {th} | {fmt(a['recall'])} | {fmt(a['recall_seen'])} | {fmt(a['precision'])} | "
                  f"{a['matched']} / {a['gt']} / {a['pred']} | {fmt(a['iou'])} | {fmt(a['center_err_m'])} | "
                  f"{fmt(a['size_err'])} | {fmt(a['yaw_err_deg'], '.1f')} |")  # fmt: skip
    th = f"{cfg.thresholds[0]:g}"
    md += ["", f"## Per class: aligned/asset, IoU ≥ {th}", "",
           "| class | GT | seen | matched | recall | recall (seen) | mean IoU | centre err (m) | size err |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for label, a in s[f"aligned/asset@{th}"].items():
        if label == "ALL" or not a["gt"]:
            continue
        md.append(f"| {label} | {a['gt']} | {a['gt_seen']} | {a['matched']} | {fmt(a['recall'])} | "
                  f"{fmt(a['recall_seen'])} | {fmt(a['iou'])} | {fmt(a['center_err_m'])} | {fmt(a['size_err'])} |")  # fmt: skip
    unsupported = sorted({u for r in results for u in r["unsupported_gt"]})
    left_out = ", ".join(unsupported) or "none"
    md += [
        "",
        f"Left out (no generator): {left_out}. Classes and generators: configs/eval_arkitscenes.yaml.",
    ]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print((out / "summary.md").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scenes", nargs="*", type=Path, help="pipeline output folders")
    ap.add_argument(
        "--gt",
        type=Path,
        default=Path("data/arkitscenes/scenes"),
        help="prepare_arkitscenes.py output",
    )
    ap.add_argument("-o", "--out", type=Path, default=Path("outputs/eval/arkitscenes"))
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--no-summary", action="store_true", help="per-scene results only")
    mode.add_argument("--summary-only", action="store_true", help="summarize OUT/scenes only")
    args = ap.parse_args()
    cfg = EvalConfig.load(args.config)

    if not args.summary_only:
        if not args.scenes:
            ap.error("give scene folders (or --summary-only)")
        (args.out / "scenes").mkdir(parents=True, exist_ok=True)
        for scene in args.scenes:
            vid = video_id(scene)
            res = evaluate_scene(scene, load_ground_truth(args.gt / vid), cfg)
            (args.out / "scenes" / f"{scene.name}.json").write_text(json.dumps(res, indent=1))
            a, r = res["alignment"], res["results"]["aligned/asset"][f"@{cfg.thresholds[0]:g}"]
            print(f"{scene.name}: scale {a['scale']:.3f}, gravity error {a['tilt_deg']:.1f} deg, camera RMSE "
                  f"{a['camera_rmse_m']:.3f} m, {len(r['matches'])} matches of {len(res['gt'])} GT boxes")  # fmt: skip
    if not args.no_summary:
        write_summary(args.out, cfg)


if __name__ == "__main__":
    sys.exit(main())
