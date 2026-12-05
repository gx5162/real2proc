"""Generate draw-level schemas for Infinigen sim generators from recorded native builds.

A generator's parameters are its random draws (see ``procgen.draws``): each call site of
``uniform`` / ``randint`` / ``choice`` / ``weighted_sample`` ... in the generator file is
one parameter. Values computed from draws (``door_thickness = U(0.05, 0.07) * depth``)
are not parameters: the draw (the 0.05-0.07 factor) is. This makes params independent,
box-bounded, and a complete description of the build.

``collect(name, seeds)`` records native builds; ``make_schema`` turns the records into a
``GeneratorSchema`` plus the name -> draw-site mapping; ``save`` / ``load`` keep them as
JSON in ``procgen/schemas/``. Regenerate with ``scripts/gen_schemas.py`` when the
Infinigen submodule changes (sites are file:line:col positions).
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from real2proc.procgen.bpy_cleanup import cleanup_new_datablocks
from real2proc.procgen.draws import (
    CHOICE,
    CLASS,
    CONTINUOUS,
    INTEGER,
    VALUE,
    Draw,
    intercept,
    site_prefixes,
)
from real2proc.procgen.schema import (
    Categorical,
    Continuous,
    GeneratorSchema,
    Integer,
    Vector,
    read_schema_file,
    schema_path,
)

# frames that only plumb values through; they do not contribute to a draw's name
_PLUMBING_FUNCS = {"create_asset", "spawn_asset", "spawn_placeholder", "__call__"}
_PLUMBING_NAMES = {"ng_inputs", "input_kwargs", "params", "kwargs"}


# generators whose sampling also happens in other Infinigen files
EXTRA_MODULES = {
    # the sim CabinetFactory wraps the shelves cabinet; its carcass is a LargeShelf.
    # plywood.py (shader variant per material class) is left out: appearance only, and
    # its draws branch on the material, so they would add many rare conditional params.
    "cabinet": [
        "infinigen.assets.objects.shelves.cabinet",
        "infinigen.assets.objects.shelves.large_shelf",
    ],
    "door": [
        "infinigen.assets.objects.elements.doors.base",
        "infinigen.assets.objects.elements.doors.panel",
        "infinigen.assets.objects.elements.doors.lite",
        "infinigen.assets.objects.elements.doors.louver",
        "infinigen.assets.utils.autobevel",  # bevel widths
        "infinigen.core.constraints.constraint_language.constants",  # door width / height
    ],
}


_OBJ = "infinigen.assets.objects"

# Static (non-articulated) generators: name -> (factory "module:Class", modules whose
# draws are params). Infinigen's indoor asset factories; no joints, exported as one link.
STATIC_GENERATORS = {
    # frame + mattress, no bedding (real2proc.procgen.static_factories)
    "bed": (
        "real2proc.procgen.static_factories:BedFactory",
        [
            f"{_OBJ}.seating.bed",
            f"{_OBJ}.seating.bedframe",
            f"{_OBJ}.seating.chairs.chair",
            f"{_OBJ}.seating.mattress",
        ],
    ),  # fmt: skip
    "sofa": (f"{_OBJ}.seating.sofa:SofaFactory", [f"{_OBJ}.seating.sofa"]),
    "armchair": (f"{_OBJ}.seating.sofa:ArmChairFactory", [f"{_OBJ}.seating.sofa"]),
    "chair": (f"{_OBJ}.seating.chairs.chair:ChairFactory", [f"{_OBJ}.seating.chairs.chair"]),
    "office_chair": (
        f"{_OBJ}.seating.chairs.office_chair:OfficeChairFactory",
        [f"{_OBJ}.seating.chairs.office_chair"],
    ),
    "dining_table": (
        f"{_OBJ}.tables.dining_table:TableDiningFactory",
        [f"{_OBJ}.tables.dining_table"],
    ),
    "coffee_table": (
        f"{_OBJ}.tables.dining_table:CoffeeTableFactory",
        [f"{_OBJ}.tables.dining_table"],
    ),
    "side_table": (f"{_OBJ}.tables.dining_table:SideTableFactory", [f"{_OBJ}.tables.dining_table"]),
    "desk": (f"{_OBJ}.shelves.simple_desk:SimpleDeskFactory", [f"{_OBJ}.shelves.simple_desk"]),
    "sidetable_desk": (
        f"{_OBJ}.shelves.simple_desk:SidetableDeskFactory",
        [f"{_OBJ}.shelves.simple_desk"],
    ),
    "bookcase": (
        f"{_OBJ}.shelves.simple_bookcase:SimpleBookcaseFactory",
        [f"{_OBJ}.shelves.simple_bookcase"],
    ),
    "large_shelf": (
        f"{_OBJ}.shelves.large_shelf:LargeShelfFactory",
        [f"{_OBJ}.shelves.large_shelf"],
    ),
    "cell_shelf": (f"{_OBJ}.shelves.cell_shelf:CellShelfFactory", [f"{_OBJ}.shelves.cell_shelf"]),
    "tv_stand": (f"{_OBJ}.shelves.cell_shelf:TVStandFactory", [f"{_OBJ}.shelves.cell_shelf"]),
}


def sim_names() -> list[str]:
    from infinigen.assets.sim_objects.mapping import OBJECT_CLASS_MAP

    return sorted(OBJECT_CLASS_MAP)


def all_names() -> list[str]:
    """Every generator a schema can be made for: Infinigen's sim objects + static ones."""
    return sorted([*sim_names(), *STATIC_GENERATORS])


def is_static(name: str) -> bool:
    return name in STATIC_GENERATORS


def generator_module(name: str):
    """(factory class, module or list of modules whose draws are params)."""
    if name in STATIC_GENERATORS:
        path, modules = STATIC_GENERATORS[name]
        mod, cls_name = path.split(":")
        cls = getattr(importlib.import_module(mod), cls_name)
        modules = [importlib.import_module(m) for m in modules]
        return cls, modules[0] if len(modules) == 1 else modules

    from infinigen.assets.sim_objects.mapping import OBJECT_CLASS_MAP

    cls = OBJECT_CLASS_MAP[name]
    module = importlib.import_module(cls.__module__)
    if name not in EXTRA_MODULES:
        return cls, module
    return cls, [module] + [importlib.import_module(m) for m in EXTRA_MODULES[name]]


def _files(module) -> dict[str, str]:
    """Site file prefix (without "|") -> filename, matching draws.intercept."""
    modules = module if isinstance(module, list) else [module]
    return {prefix.rstrip("|"): f for f, prefix in site_prefixes(modules).items()}


# ------------------------------------------------------------------ recording


def record_build(name: str, seed: int, keep_object: bool = False):
    """Native build under ``seed`` with all draws recorded; returns (obj | None, draws)."""
    import bpy
    from infinigen.core.util.math import FixedSeed

    cls, module = generator_module(name)

    def sample_joints():
        # Infinigen draws joint dynamics from the unseeded global RNG at export time
        if is_static(name):
            return  # no joints
        with FixedSeed(seed):
            cls.sample_joint_parameters()

    # FixedSeed around the constructor too: some factories draw before seeding
    # themselves (CoffeeTableFactory's dimensions), i.e. from the global RNG state
    if keep_object:
        with FixedSeed(seed), intercept(module, "record") as log:
            obj = cls(seed).spawn_asset(i=0)
            sample_joints()
        return obj, log.draws
    with cleanup_new_datablocks(), FixedSeed(seed), intercept(module, "record") as log:
        cls(seed).spawn_asset(i=0)
        sample_joints()
    # materials / node groups from the build accumulate and slow later builds
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    return None, log.draws


def collect(name: str, seeds) -> list[list[Draw]]:
    return [record_build(name, s)[1] for s in seeds]


# ------------------------------------------------------------------ naming


@cache
def _module_ast(filename: str):
    tree = ast.parse(Path(filename).read_text())
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.setdefault((node.lineno, node.col_offset), node)
    return tree, parents, calls


def _snake(s: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()


def _target_name(t) -> str | None:
    if isinstance(t, ast.Name):
        return t.id
    if isinstance(t, ast.Attribute):
        return t.attr
    if isinstance(t, (ast.Tuple, ast.List)) and t.elts:
        return _target_name(t.elts[0])
    if isinstance(t, ast.Subscript):  # out["key"] = ... -> key
        if isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
            return t.slice.value
        return _target_name(t.value)
    return None


def _call_name(filename: str, line: int, col: int) -> str | None:
    """Readable name for the call at (line, col): enclosing dict keys / keyword /
    assignment target, innermost last, e.g. 'slider_joint.damping'."""
    _, parents, calls = _module_ast(filename)
    node = calls.get((line, col))
    if node is None:
        return None
    parts: list[str] = []
    child = node
    while child in parents:
        parent = parents[child]
        if isinstance(parent, ast.Dict) and child in parent.values:
            key = parent.keys[parent.values.index(child)]
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                parts.append(key.value)
        elif isinstance(parent, (ast.Tuple, ast.List)) and isinstance(
            parents.get(parent), (ast.Dict, ast.keyword, ast.Assign, ast.Return)
        ):
            parts.append(str(parent.elts.index(child)))
        elif isinstance(parent, ast.keyword) and parent.arg not in _PLUMBING_NAMES:
            parts.append(parent.arg)
        elif isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            tname = _target_name(targets[0])
            if tname and tname not in _PLUMBING_NAMES:
                parts.append(tname)
            break
        elif isinstance(parent, (ast.If, ast.While, ast.IfExp)) and child is parent.test:
            parts.append(f"cond_l{line}")
            break
        elif isinstance(parent, (ast.stmt, ast.FunctionDef)):
            break
        child = parent
    if not parts:
        return None
    parts.reverse()
    # "dims", "0" -> "dims[0]"
    out = []
    for p in parts:
        if p.isdigit() and out:
            out[-1] = f"{out[-1]}[{p}]"
        else:
            out.append(_snake(p))
    return ".".join(out)


def _parse_site(site: str, files: dict[str, str]):
    """-> ([(filename, func, line, col), ...] outer first, occurrence index)."""
    site, _, occ = site.partition("#")
    frames = []
    # frames are joined by ">", which also occurs in names like "<listcomp>"; a separator
    # always follows a column number
    for f in re.split(r"(?<=\d)>", site):
        stem, _, f = f.rpartition("|")
        func, line, col = f.rsplit(":", 2)
        frames.append((files[stem], func, int(line), int(col)))
    return frames, int(occ) if occ else 0


def site_names(files: dict[str, str], sites) -> dict[str, str]:
    """Unique readable param name for each draw site."""
    raw = {}
    for site in sites:
        frames, occ = _parse_site(site, files)
        parts = []
        for k, (filename, func, line, col) in enumerate(frames):
            innermost = k == len(frames) - 1
            if func in _PLUMBING_FUNCS and not innermost:
                continue
            n = _call_name(filename, line, col)
            if n is None and innermost:
                n = f"{_snake(func)}_l{line}"
            if n:
                parts.append(n)
        if frames[0][1] == "sample_joint_parameters" and not parts[0].startswith("joint"):
            parts.insert(0, "joint")
        name = "/".join(parts) + (f"_{occ + 1}" if occ else "")
        raw[site] = name
    # disambiguate collisions in source order
    out, used = {}, defaultdict(int)

    def order(s):
        frames, occ = _parse_site(s, files)
        return frames[-1][0], frames[-1][2], frames[-1][3], occ

    for site in sorted(raw, key=order):
        base = raw[site]
        used[base] += 1
        out[site] = base if used[base] == 1 else f"{base}_{used[base]}"
    return out


# ------------------------------------------------------------------ schema


@dataclass
class AutoSchema:
    schema: GeneratorSchema
    sites: dict[str, str]  # param name -> draw site

    @property
    def names(self) -> dict[str, str]:  # draw site -> param name
        return {s: n for n, s in self.sites.items()}


def make_schema(name: str, runs: list[list[Draw]]) -> AutoSchema:
    _, module = generator_module(name)
    by_site: dict[str, list[Draw]] = defaultdict(list)
    for draws in runs:
        for d in draws:
            by_site[d.site].append(d)
    files = _files(module)
    names = site_names(files, by_site)
    n_runs = len(runs)
    params = []
    for site, draws in sorted(by_site.items(), key=lambda kv: names[kv[0]]):
        d0 = draws[0]
        freq = len(draws) / n_runs
        common = {"name": names[site], "conditional": freq < 1.0}
        if d0.kind == CONTINUOUS:
            lows = [min(d.low, d.high) for d in draws if d.low is not None]
            highs = [max(d.low, d.high) for d in draws if d.high is not None]
            values = [
                v for d in draws for v in (d.value if isinstance(d.value, list) else [d.value])
            ]
            if lows:  # union of the bounds at each call (normal: loc +- 5 sigma)
                low, high = min(lows), max(highs)
            else:  # unbounded: use the observed envelope
                low, high = min(values), max(values)
            fixed = low == high
            if isinstance(d0.value, list):
                sizes = {len(d.value) for d in draws}
                params.append(
                    Vector(
                        **common,
                        fixed=fixed,
                        size=sizes.pop() if len(sizes) == 1 else None,
                        max_size=max(len(d.value) for d in draws),
                        low=low,
                        high=high,
                    )
                )
            else:
                params.append(Continuous(**common, fixed=fixed, low=low, high=high))
        elif d0.kind == INTEGER and isinstance(d0.value, list):
            sizes = {len(d.value) for d in draws}
            low, high = min(d.low for d in draws), max(d.high for d in draws)
            params.append(
                Vector(
                    **common,
                    fixed=low == high,
                    size=sizes.pop() if len(sizes) == 1 else None,
                    max_size=max(len(d.value) for d in draws),
                    low=low,
                    high=high,
                    integer=True,
                )
            )
        elif d0.kind == INTEGER:
            low = min(d.low for d in draws)
            high = max(d.high for d in draws)
            params.append(Integer(**common, fixed=low == high, low=int(low), high=int(high)))
        elif d0.kind in (CHOICE, CLASS):
            if d0.kind == CLASS:
                # the registry itself can depend on earlier draws (pepper_grinder picks
                # one of two); use the union, weighted by how often each was offered
                totals: dict[str, float] = defaultdict(float)
                for d in draws:
                    norm = sum(d.weights)
                    for o, w in zip(d.options, d.weights):
                        totals[o] += w / norm / len(draws)
                choices, labels = tuple(totals), ()
                weights = [totals[c] for c in choices]
            else:
                # value = index into the options at the call; options may depend on
                # earlier draws (e.g. choice([0.0, -side])), indices stay meaningful
                n = max(len(d.options) for d in draws)
                same_w = len({tuple(d.weights or ()) for d in draws}) == 1
                weights = (d0.weights if same_w else None) or [1.0] * n
                choices = tuple(range(n))
                labels = tuple(
                    "|".join(sorted({str(d.options[i]) for d in draws if i < len(d.options)}))
                    for i in range(n)
                )
            nonzero = [i for i, w in enumerate(weights) if w > 0]
            params.append(
                Categorical(
                    **common,
                    fixed=len(nonzero) == 1,
                    choices=choices,
                    weights=tuple(float(w) for w in weights),
                    labels=labels,
                )
            )
        elif d0.kind == VALUE:  # random_general specs without static bounds
            values = [d.value for d in draws]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                params.append(
                    Continuous(
                        **common,
                        fixed=min(values) == max(values),
                        low=min(values),
                        high=max(values),
                    )
                )
            else:
                seen = sorted({json.dumps(v) for v in values})
                params.append(
                    Categorical(
                        **common,
                        fixed=len(seen) == 1,
                        choices=tuple(json.loads(v) for v in seen),
                        weights=(1.0,) * len(seen),
                    )
                )
        else:  # pragma: no cover
            raise ValueError(d0.kind)
    schema = GeneratorSchema(name=name, params=tuple(params))
    return AutoSchema(schema, {names[s]: s for s in by_site})


def save(auto: AutoSchema, path: Path | None = None) -> Path:
    path = path or schema_path(auto.schema.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema": auto.schema.to_dict(), "sites": auto.sites}
    path.write_text(json.dumps(data, indent=1) + "\n")
    read_schema_file.cache_clear()
    load.cache_clear()
    return path


@cache
def load(name: str) -> AutoSchema:
    data = read_schema_file(name)
    return AutoSchema(GeneratorSchema.from_dict(data["schema"]), data["sites"])
