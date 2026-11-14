"""Generate one shard of inverse-model training data (synth.objects.datagen): n samples
of one generator, each with encoded params and 24 views (RGBA, depth, cameras).

    python scripts/gen_train_data.py cabinet --seed 7 -n 100

Writes <out>/<generator>/shard_<seed>.npz. The file appears only when the shard is
finished. Every shard needs its own seed; an existing shard is an error. For more data,
run more shards with other seeds: on a cluster one Slurm array task per shard
(scripts/slurm/gen_train_data.sh); locally e.g.

    seq 1 6 | xargs -P 6 -I{} python scripts/gen_train_data.py cabinet --seed {} -n 100

Single failed samples (a param outside the schema bounds, a crashed build) are reported
and left out of the shard. Exits non-zero if no sample succeeded.
"""

import argparse
import os
import sys
import time

from real2proc.procgen.schema import SCHEMAS
from real2proc.synth.objects.datagen import RenderConfig, generate_shard


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("generator", choices=sorted(SCHEMAS))
    ap.add_argument("--seed", type=int, default=None, help="shard seed (default: random)")
    ap.add_argument("-n", "--num", type=int, default=100, help="samples in the shard")
    ap.add_argument("-o", "--out", default="data/synth/objects")
    ap.add_argument("--views", type=int, default=RenderConfig.n_views)
    ap.add_argument("--resolution", type=int, default=RenderConfig.resolution)
    ap.add_argument("--engine", default=RenderConfig.engine, choices=["cycles", "eevee"])
    ap.add_argument("--samples", type=int, default=RenderConfig.samples, help="samples per pixel")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "big") >> 1
    cfg = RenderConfig(
        n_views=args.views, resolution=args.resolution, engine=args.engine, samples=args.samples
    )
    print(
        f"{args.generator} shard seed {seed}: {args.num} samples x {cfg.n_views} views", flush=True
    )
    t0 = time.time()
    res = generate_shard(args.generator, args.num, seed, args.out, cfg)
    print(
        f"done: {len(res['done'])} samples, {len(res['failed'])} failed, "
        f"{time.time() - t0:.0f}s -> {res['path']}",
        flush=True,
    )
    if res["path"] is None:
        sys.exit("no sample succeeded")


if __name__ == "__main__":
    main()
