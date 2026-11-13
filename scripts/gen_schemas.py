"""Generate the parameter schemas of Infinigen sim generators (procgen/schemas/*.json).

    python scripts/gen_schemas.py                    # all generators, 100 seeds
    python scripts/gen_schemas.py -n toaster oven -k 300

Seeds 0..k-1 are recorded (tests use other seeds, so unseen branches show up there).
Re-run after updating the Infinigen submodule: draw sites are file:line:col positions.
"""

import argparse
import time

from real2proc.procgen import autoschema


def main():
    from infinigen.assets.sim_objects.mapping import OBJECT_CLASS_MAP

    default = sorted(OBJECT_CLASS_MAP)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-n", "--names", nargs="+", default=default, choices=sorted(OBJECT_CLASS_MAP))
    ap.add_argument("-k", "--seeds", type=int, default=100)
    args = ap.parse_args()

    for name in args.names:
        t = time.time()
        runs = autoschema.collect(name, range(args.seeds))
        auto = autoschema.make_schema(name, runs)
        path = autoschema.save(auto)
        ps = auto.schema.params
        cond = [p for p in ps if p.conditional]
        fixed = [p for p in ps if p.fixed]
        joint = [p for p in ps if p.name.startswith("joint/") and not p.fixed]
        print(
            f"{name:15s} {len(ps):3d} params ({len(ps) - len(joint) - len(fixed)} free geometry/"
            f"material, {len(joint)} joint, {len(fixed)} fixed, {len(cond)} conditional) "
            f"{time.time() - t:6.1f}s -> {path.name}",
            flush=True,
        )


if __name__ == "__main__":
    main()
