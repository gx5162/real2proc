"""Stage C (inverse model): Infinigen generator params for every object of a scene.

    python scripts/run_inverse.py outputs/scenes/kitchen
    python scripts/run_inverse.py outputs/scenes/kitchen --export

Needs stage B's instances.json and crops (scripts/run_instances.py) and a trained C1
checkpoint (scripts/train_inverse.py). Each object's crops go through the model; the
prediction is the medoid of all samples. Objects whose generator the model was not
trained on are skipped and listed. Writes <scene>/params.json (format:
src/real2proc/io/programs.py).

--export builds every predicted asset in Blender and exports it (URDF by default) to
<scene>/assets/<id>/, for checking and for placement (stage D).

Settings come from configs/inverse.yaml. Skips if params.json exists, unless --force.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from real2proc.io.instances import Instances
from real2proc.io.programs import JSON_NAME, ObjectParams, Programs

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "inverse.yaml"


def export_all(scene: Path, programs: Programs, fmt: str):
    """Build and export every object to assets/<id>/. assets/ is cleared first: ids
    change between stage B runs, and a stale asset under a reused id would be placed."""
    import shutil

    from real2proc.procgen.export import export_asset

    shutil.rmtree(scene / "assets", ignore_errors=True)
    for o in programs.objects:
        out = scene / "assets" / str(o.id)
        t0 = time.time()
        try:
            path = export_asset(o.generator, o.params, out, fmt=fmt, seed=o.seed)
        except Exception as e:  # noqa: BLE001 -- one failed build must not lose the others
            print(f"  {o.id:3d}  {o.generator:14s} export FAILED: {type(e).__name__}: {e}")
            continue
        print(
            f"  {o.id:3d}  {o.generator:14s} -> {path.relative_to(scene)} ({time.time() - t0:.0f} s)"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="scene directory from run_instances.py")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--checkpoint")
    ap.add_argument("--device")
    ap.add_argument("--num-samples", type=int)
    ap.add_argument("--sampling-steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--export", action="store_true", help="build and export every asset")
    ap.add_argument("--export-format", choices=["urdf", "mjcf", "usd"])
    ap.add_argument("--force", action="store_true", help="rerun even if params.json exists")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for key in ("checkpoint", "device", "num_samples", "sampling_steps", "seed", "export_format"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    scene = Path(args.scene)
    if (scene / JSON_NAME).exists() and not args.force:
        print(f"{scene / JSON_NAME} exists; skipping (--force to rerun)")
        if args.export:
            export_all(scene, Programs.load(scene), cfg["export_format"])
        return
    instances = Instances.load(scene)

    from real2proc.inverse.predict import InverseModel

    t0 = time.time()
    try:
        model = InverseModel(cfg["checkpoint"], cfg["device"], cfg["sampling_steps"])
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print(f"loaded {cfg['checkpoint']} ({time.time() - t0:.1f} s); trained on "
          f"{', '.join(model.trained)}", flush=True)  # fmt: skip

    programs = Programs(checkpoint=cfg["checkpoint"], objects=[])
    for obj in instances.objects:
        if not model.covers(obj.generator):
            programs.skipped[obj.id] = f"model was not trained on {obj.generator!r}"
            continue
        if not obj.crops:
            programs.skipped[obj.id] = "no crops"
            continue
        crops = [np.asarray(Image.open(scene / c).convert("RGBA")) for c in obj.crops]
        t0 = time.time()
        pred = model.predict(crops, obj.generator, cfg["num_samples"], cfg["seed"] + obj.id)
        programs.objects.append(
            ObjectParams(
                id=obj.id,
                generator=obj.generator,
                params=pred.params,
                seed=cfg["seed"],
                view=obj.crops[pred.view],
                spread=round(pred.spread, 4),
                num_samples=len(pred.samples),
                x=[round(float(v), 5) for v in pred.x],
            )
        )
        print(f"  {obj.id:3d}  {obj.generator:14s} {len(crops)} crops x {cfg['num_samples']} "
              f"samples, spread {pred.spread:.2f} ({time.time() - t0:.1f} s)", flush=True)  # fmt: skip
    for oid, reason in programs.skipped.items():
        print(f"  {oid:3d}  skipped: {reason}")
    programs.save(scene)
    print(f"wrote {len(programs.objects)} objects to {scene / JSON_NAME}")

    if args.export:
        del model
        export_all(scene, programs, cfg["export_format"])


if __name__ == "__main__":
    main()
