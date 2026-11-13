"""Build an asset from schema params and export it for simulation.

    python scripts/export_asset.py -n cabinet --sample-seed 3 -f urdf -o outputs/sim/cab3
    python scripts/export_asset.py -n drawer --params my_params.json -f mjcf -o outputs/sim/d0

``--params`` takes a JSON dict of schema params, or a ``params.json`` written by a
previous export (``{"generator", "seed", "params"}``).
"""

import argparse
import json
from pathlib import Path

from real2proc.procgen.build import sample_params
from real2proc.procgen.export import FORMATS, export_asset
from real2proc.procgen.generator import GENERATORS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-n", "--name", required=True, choices=sorted(GENERATORS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--params", type=Path, help="JSON file of schema params")
    src.add_argument("--sample-seed", type=int, help="sample params from the prior")
    ap.add_argument("-f", "--format", default="urdf", choices=FORMATS)
    ap.add_argument("-o", "--out-dir", type=Path, required=True)
    ap.add_argument("-s", "--seed", type=int, default=None, help="appearance/physics seed")
    ap.add_argument("--visual-only", action="store_true", help="skip collision meshes")
    args = ap.parse_args()

    seed = args.seed
    if args.params:
        data = json.loads(args.params.read_text())
        if "params" in data:
            seed = data.get("seed", 0) if seed is None else seed
            data = data["params"]
        params = data
    else:
        params = sample_params(args.name, args.sample_seed)
    seed = 0 if seed is None else seed

    path = export_asset(
        args.name, params, args.out_dir, args.format, seed=seed, visual_only=args.visual_only
    )
    print(path)


if __name__ == "__main__":
    main()
