"""Evaluate stage C models on the synthetic held-out objects, DI-PCG style: build the
predicted and the true asset and compare shapes (CD, EMD, F-Score, real2proc.eval.shape),
plus the param error in the model's encoding. Any number of checkpoints, scored on the
same objects and views.

    # everything in one process (local GPU + Blender)
    python scripts/eval_inverse.py all --data data/synth/objects -o outputs/eval/c1 \\
        --ckpt c1=logs/c1_all/last.pt
    # or in three steps (scripts/slurm/eval_inverse.sh runs them on Slurm)
    python scripts/eval_inverse.py predict --data D -o OUT --ckpt a=A.pt --ckpt b=B.pt
    python scripts/eval_inverse.py metrics -o OUT --index 3     # one generator (CPU, bpy)
    python scripts/eval_inverse.py summary -o OUT

predict (GPU): for every object of --split ("test" = the half of the rendered test
split kept for final scores, "val" the other half; inverse.data.objects), picks --views
views with a fixed seed and samples --samples param vectors per view with each model.
Two picks per view: the medoid of the samples (what the pipeline uses) and the first
sample alone. Writes OUT/run.json and OUT/predictions.jsonl.

metrics (CPU, bpy + Infinigen): builds the true asset of every object of one generator
(from params.txt and its seed) and each prediction, samples surfaces, scores them.
Baseline row "random object": another held-out object's true asset of the same
generator, i.e. a model that ignores the image. Writes OUT/metrics/<generator>.jsonl.
Assets are built in their rest pose (joints closed).

summary: OUT/summary.md (tables in the layout of DI-PCG's Table 1, plus per generator)
and OUT/summary.csv. Means are over a generator's views, then over generators (each
generator weighs the same). A prediction whose asset fails to build is left out of the
shape means and counted in "failed".
"""

import argparse
import csv
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from real2proc.eval.shape import (
    NORMALIZATIONS,
    NUM_POINTS,
    THRESHOLDS,
    param_mae,
    sample_surface,
    shape_metrics,
)

PICKS = ("medoid", "first")
BASELINE = "random object"


# ------------------------------------------------------------------ predict


def held_out_views(data, generator, split, views, seed, max_objects=None):
    """{sample id: [list lines of the chosen views]} of ``generator``'s ``split`` objects."""
    from real2proc.inverse.data.objects import split_held_out
    from real2proc.synth.objects.datagen import LIST_FILES

    lines = (Path(data) / generator / LIST_FILES["test"]).read_text().split()
    by_object = defaultdict(list)
    for line in lines:
        by_object[line.split("/")[0]].append(line)
    ids = split_held_out(by_object)[split][:max_objects]
    out = {}
    for sid in ids:
        rng = np.random.default_rng([seed, zlib.crc32(sid.encode())])
        options = sorted(by_object[sid])
        out[sid] = sorted(rng.choice(options, min(views, len(options)), replace=False).tolist())
    return out


def partners(ids, seed):
    """Each object -> another object of the same list (the baseline's 'prediction')."""
    if len(ids) < 2:
        return {}
    rng = np.random.default_rng(seed)
    return {
        sid: ids[(i + 1 + int(rng.integers(len(ids) - 1))) % len(ids)] for i, sid in enumerate(ids)
    }


def cmd_predict(args):
    import torch
    from PIL import Image

    from real2proc.inverse.data.objects import load_generators, to_dino_input
    from real2proc.inverse.predict import InverseModel, medoid, sample

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = dict(_parse_ckpt(c) for c in args.ckpt)
    index = {g["name"]: g for g in load_generators(args.data)}
    names = args.generators or [n for n, g in index.items() if g.get("test", 0) >= 2]

    objects = {}  # generator -> {sid: views}
    for name in names:
        objects[name] = held_out_views(
            args.data, name, args.split, args.views, args.seed, args.max_objects
        )
    run = {
        "data": str(Path(args.data).resolve()),
        "split": args.split,
        "views": args.views,
        "samples": args.samples,
        "sampling_steps": args.sampling_steps,
        "seed": args.seed,
        "models": models,
        "generators": [n for n in names if objects[n]],
        "objects": objects,
        "partners": {n: partners(sorted(objects[n]), args.seed) for n in names},
    }
    (out / "run.json").write_text(json.dumps(run, indent=1))

    with open(out / "predictions.jsonl", "w") as f:
        for model_name, path in models.items():
            model = InverseModel(path, "cuda", args.sampling_steps)
            for name in run["generators"]:
                if not model.covers(name):
                    print(f"{model_name}: not trained on {name}, skipped", flush=True)
                    continue
                g = model.generators[name]
                views = [(sid, line) for sid, lines in objects[name].items() for line in lines]
                t0 = time.time()
                for b in range(0, len(views), args.batch):
                    chunk = views[b : b + args.batch]
                    images = np.stack(
                        [
                            to_dino_input(
                                np.asarray(
                                    Image.open(Path(args.data) / name / line).convert("RGBA")
                                )
                            )
                            for _, line in chunk
                        ]
                    )
                    with torch.no_grad():
                        y = model.dino(torch.from_numpy(images).to("cuda"))
                        y = y.repeat_interleave(args.samples, dim=0)
                        xs = sample(
                            model.model, model.diffusion, y, g["id"], g["dim"], args.seed + b
                        )
                    for (sid, line), s in zip(
                        chunk, xs.reshape(len(chunk), args.samples, -1), strict=True
                    ):
                        m = medoid(s)
                        rec = {
                            "model": model_name, "generator": name, "sample": sid, "view": line,
                            "x": {"medoid": s[m].tolist(), "first": s[0].tolist()},
                            "spread": float(np.linalg.norm(s - s[m], axis=1).mean()),
                        }  # fmt: skip
                        f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"{model_name} {name}: {len(views)} views, {time.time() - t0:.0f}s", flush=True
                )
            del model
            torch.cuda.empty_cache()
    print(f"wrote {out / 'predictions.jsonl'}", flush=True)


def _parse_ckpt(s):
    name, sep, path = s.partition("=")
    if not sep or not name or not path:
        raise SystemExit(f"--ckpt takes NAME=PATH, got {s!r}")
    if not Path(path).is_file():
        raise SystemExit(f"no checkpoint at {path}")
    return name, str(Path(path).resolve())


# ------------------------------------------------------------------ metrics


def mesh_triangles(obj):
    """World-space (verts [V, 3], tris [T, 3]) of an object's evaluated mesh."""
    import bpy

    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tris)
    finally:
        ev.to_mesh_clear()
    mw = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3], tris.reshape(-1, 3)


def surface_points(name, params, seed, rng):
    """Build ``name`` with ``params`` and sample its surface."""
    import bpy

    from real2proc.procgen.bpy_cleanup import cleanup_new_datablocks
    from real2proc.procgen.build import build_asset

    with cleanup_new_datablocks():
        verts, tris = mesh_triangles(build_asset(name, params, seed))
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    return sample_surface(verts, tris, NUM_POINTS, rng)


def cmd_metrics(args):
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS

    out = Path(args.out)
    run = json.loads((out / "run.json").read_text())
    names = run["generators"]
    if args.index is not None:
        if args.index >= len(names):
            print(f"task {args.index}: only {len(names)} generators, nothing to do")
            return
        names = [names[args.index]]
    elif args.generator:
        names = [args.generator]
    preds = defaultdict(list)
    with open(out / "predictions.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            preds[rec["generator"]].append(rec)
    (out / "metrics").mkdir(exist_ok=True)

    for name in names:
        t0 = time.time()
        enc = ParamEncoding(SCHEMAS[name])
        rng = np.random.default_rng([run["seed"], zlib.crc32(name.encode())])
        truth, gt_pts = {}, {}
        for sid in run["objects"][name]:
            d = Path(run["data"]) / name / sid
            meta = json.loads((d / "sample.json").read_text())
            truth[sid] = meta
            gt_pts[sid] = surface_points(
                name, json.loads((d / "params.txt").read_text()), meta["seed"], rng
            )

        rows = []
        for sid, other in run["partners"][name].items():
            t, o = truth[sid], truth[other]
            rows.append({
                "model": BASELINE, "pick": "-", "generator": name, "sample": sid, "view": None,
                "param_mae": param_mae(o["x"], t["x"], t["x_mask"]),
                "shape": shape_metrics(gt_pts[other], gt_pts[sid], rng),
            })  # fmt: skip
        for rec in preds[name]:
            t = truth[rec["sample"]]
            built = {}
            for pick in PICKS:
                x = rec["x"][pick]
                row = {
                    "model": rec["model"], "pick": pick, "generator": name, "sample": rec["sample"],
                    "view": rec["view"], "param_mae": param_mae(x, t["x"], t["x_mask"]),
                }  # fmt: skip
                key = tuple(np.round(x, 6))
                try:
                    if key not in built:
                        built[key] = surface_points(name, enc.decode(np.asarray(x)), t["seed"], rng)
                    row["shape"] = shape_metrics(built[key], gt_pts[rec["sample"]], rng)
                except Exception as e:  # noqa: BLE001 -- a failed build is a result
                    row["error"] = f"{type(e).__name__}: {e}"
                    print(
                        f"FAILED {rec['model']} {name} {rec['view']} {pick}: {row['error']}",
                        flush=True,
                    )
                rows.append(row)
        with open(out / "metrics" / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(
            f"{name}: {len(truth)} objects, {len(rows)} rows, {time.time() - t0:.0f}s", flush=True
        )


# ------------------------------------------------------------------ summary


def _metric_names():
    return ["cd", "emd"] + [f"f@{t:g}" for t in THRESHOLDS]


def cmd_summary(args):
    out = Path(args.out)
    run = json.loads((out / "run.json").read_text())
    rows = [
        json.loads(line)
        for p in sorted((out / "metrics").glob("*.jsonl"))
        for line in p.read_text().splitlines()
    ]
    if not rows:
        raise SystemExit(f"no metrics in {out / 'metrics'}; run the metrics step first")
    missing = sorted(set(run["generators"]) - {r["generator"] for r in rows})

    # per (model, pick, generator): means over views
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c = cells[(r["model"], r["pick"], r["generator"])]
        c["param_mae"].append(r["param_mae"])
        c["n"].append(1)
        if "error" in r:
            c["failed"].append(1)
            continue
        for mode in NORMALIZATIONS:
            for m in _metric_names():
                c[f"{mode}/{m}"].append(r["shape"][mode][m])
    per_gen = {
        k: {m: float(np.mean(v)) if m not in ("n", "failed") else len(v) for m, v in c.items()}
        for k, c in cells.items()
    }
    labels = sorted(
        {(m, p) for m, p, _ in per_gen},
        key=lambda k: (k[0] == BASELINE, k[0], PICKS.index(k[1]) if k[1] in PICKS else 9),
    )
    gens = sorted({g for *_, g in per_gen})

    def label(k):
        return (
            k[0]
            if k[0] == BASELINE
            else f"{k[0]} ({'medoid of ' + str(run['samples']) if k[1] == 'medoid' else '1 sample'})"
        )

    def overall(k, metric):
        vals = [per_gen[(*k, g)].get(metric) for g in gens if (*k, g) in per_gen]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float("nan")

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "pick", "generator", "metric", "value"])
        for (model, pick, g), c in sorted(per_gen.items()):
            for metric, v in sorted(c.items()):
                w.writerow([model, pick, g, metric, v])
        for k in labels:
            for metric in ["param_mae"] + [
                f"{mode}/{m}" for mode in NORMALIZATIONS for m in _metric_names()
            ]:
                w.writerow([k[0], k[1], "ALL", metric, overall(k, metric)])

    md = [f"# Stage C evaluation: {run['split']} split", ""]
    md.append(
        f"{len(gens)} generators, {run['views']} views per object, {run['samples']} samples per view "
        f"({run['sampling_steps']} sampling steps), seed {run['seed']}. Data: `{run['data']}`."
    )
    md.append(
        f"Shapes: {NUM_POINTS} surface points per mesh, EMD on 2048. Means over views, then over "
        "generators. CD / EMD in units of the normalized object (largest bbox side = 1)."
    )
    if missing:
        md.append(f"\n**Missing generators (no metrics yet): {', '.join(missing)}**")
    for mode, what in (
        ("shape", "each mesh normalized on its own (shape only)"),
        ("size", "both scaled by the true object's size (wrong dimensions count)"),
    ):
        md += ["", f"## Overall, {mode} normalization: {what}", ""]
        head = (
            ["model", "CD ↓", "EMD ↓"]
            + [f"F@{t:g} ↑" for t in THRESHOLDS]
            + ["param MAE ↓", "failed builds"]
        )
        md += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for k in labels:
            vals = [overall(k, f"{mode}/{m}") for m in _metric_names()] + [overall(k, "param_mae")]
            fails = sum(per_gen[(*k, g)].get("failed", 0) for g in gens if (*k, g) in per_gen)
            total = sum(per_gen[(*k, g)]["n"] for g in gens if (*k, g) in per_gen)
            md.append(
                f"| {label(k)} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {fails}/{total} |"
            )
    for metric, title in (
        ("shape/cd", "CD ↓ (shape normalization)"),
        (f"shape/f@{THRESHOLDS[0]:g}", f"F@{THRESHOLDS[0]:g} ↑ (shape normalization)"),
        ("param_mae", "param MAE ↓"),
    ):
        md += ["", f"## Per generator: {title}", ""]
        md += [
            "| generator | " + " | ".join(label(k) for k in labels) + " |",
            "|" + "---|" * (len(labels) + 1),
        ]
        for g in gens:
            vals = [per_gen.get((*k, g), {}).get(metric) for k in labels]
            md.append(
                f"| {g} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + " |"
            )
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print((out / "summary.md").read_text())


# ------------------------------------------------------------------ CLI


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pred_args = argparse.ArgumentParser(add_help=False)
    pred_args.add_argument("--data", required=True, help="dataset root (generators.json)")
    pred_args.add_argument("--ckpt", action="append", required=True, help="NAME=PATH, repeatable")
    pred_args.add_argument("--split", default="test", choices=["val", "test"])
    pred_args.add_argument("--views", type=int, default=2, help="views per object")
    pred_args.add_argument("--samples", type=int, default=8, help="param samples per view")
    pred_args.add_argument("--sampling-steps", type=int, default=100)
    pred_args.add_argument(
        "--generators", nargs="+", default=None, help="default: all with held-out data"
    )
    pred_args.add_argument(
        "--max-objects", type=int, default=None, help="per generator (quick runs)"
    )
    pred_args.add_argument("--batch", type=int, default=16, help="views per sampling batch")
    pred_args.add_argument("--seed", type=int, default=0)
    out_arg = argparse.ArgumentParser(add_help=False)
    out_arg.add_argument("-o", "--out", required=True, help="output folder")

    sub.add_parser("predict", parents=[pred_args, out_arg], help="sample params (GPU)")
    m = sub.add_parser("metrics", parents=[out_arg], help="build assets and score (bpy)")
    which = m.add_mutually_exclusive_group()
    which.add_argument("--generator", help="one generator (default: all)")
    which.add_argument("--index", type=int, help="the i-th generator of run.json (Slurm array)")
    sub.add_parser("summary", parents=[out_arg], help="tables")
    sub.add_parser("all", parents=[pred_args, out_arg], help="predict, metrics, summary")
    args = ap.parse_args()

    if args.cmd in ("predict", "all"):
        cmd_predict(args)
    if args.cmd in ("metrics", "all"):
        if args.cmd == "all":
            args.index = args.generator = None
        cmd_metrics(args)
    if args.cmd in ("summary", "all"):
        cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
