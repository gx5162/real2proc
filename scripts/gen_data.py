"""Generate inverse-model train / test data in DI-PCG's dataset layout
(synth.objects.datagen): renders n samples of one generator (one folder per object with
params.txt, sample.json and 24 RGBA + depth PNGs), then rebuilds the index (list files,
params_dict.txt, generators.json) from everything rendered so far.

    python scripts/gen_data.py cabinet --seed 7 -n 100
    python scripts/gen_data.py cabinet --seed 8 -n 10 --split test
    python scripts/gen_data.py --index-only -o data/synth/objects

Writes <out>/<generator>/<seed>_<i>/ and appends finished samples to
<out>/<generator>/manifests/<split>_<seed>.txt. Every run needs its own seed; a reused
seed is an error. For more data, run more seeds. Runs in parallel should pass
--no-index and rebuild it once at the end (--index-only), so they don't race on the
list files; scripts/slurm/gen_data.sh does this in one command. Locally e.g.

    seq 1 6 | xargs -P 6 -I{} python scripts/gen_data.py cabinet --seed {} -n 100 --no-index
    python scripts/gen_data.py --index-only

Single failed samples (a param outside the schema bounds, a crashed build) are reported
and skipped. Exits non-zero if no sample succeeded.
"""

import argparse
import os
import sys
import time

from real2proc.procgen.schema import SCHEMAS
from real2proc.synth.objects.datagen import SPLITS, RenderConfig, build_index, generate_samples


def print_index(index):
    for g in index["generators"]:
        if "train" in g:
            print(f"  {g['name']:16s} id {g['id']:2d}  train {g['train']:6d}  test {g['test']:5d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("generator", nargs="?", choices=sorted(SCHEMAS))
    ap.add_argument("--seed", type=int, default=None, help="task seed (default: random)")
    ap.add_argument("-n", "--num", type=int, default=100, help="samples to render")
    ap.add_argument("-o", "--out", default="data/synth/objects")
    ap.add_argument("--split", default="train", choices=SPLITS)
    ap.add_argument("--views", type=int, default=RenderConfig.n_views)
    ap.add_argument("--resolution", type=int, default=RenderConfig.resolution)
    ap.add_argument("--engine", default=RenderConfig.engine, choices=["cycles", "eevee"])
    ap.add_argument("--samples", type=int, default=RenderConfig.samples, help="samples per pixel")
    index = ap.add_mutually_exclusive_group()
    index.add_argument("--no-index", action="store_true", help="render only")
    index.add_argument("--index-only", action="store_true", help="rebuild the index only")
    args = ap.parse_args()

    if args.index_only:
        print(f"index of {args.out}:", flush=True)
        print_index(build_index(args.out))
        return
    if args.generator is None:
        ap.error("a generator is required unless --index-only")

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "big") >> 1
    cfg = RenderConfig(
        n_views=args.views, resolution=args.resolution, engine=args.engine, samples=args.samples
    )
    print(
        f"{args.generator} {args.split} seed {seed}: {args.num} samples x {cfg.n_views} views",
        flush=True,
    )
    t0 = time.time()
    res = generate_samples(args.generator, args.num, seed, args.out, args.split, cfg)
    print(
        f"done: {len(res['done'])} samples, {len(res['failed'])} failed, "
        f"{time.time() - t0:.0f}s -> {res['manifest']}",
        flush=True,
    )
    if not args.no_index:
        print(f"index of {args.out}:", flush=True)
        print_index(build_index(args.out))
    if not res["done"]:
        sys.exit("no sample succeeded")


if __name__ == "__main__":
    main()
