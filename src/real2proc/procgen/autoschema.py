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


def generator_module(name: str):
    """(factory class, module or list of modules whose draws are params)."""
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
        with FixedSeed(seed):
            cls.sample_joint_parameters()

    if keep_object:
        with intercept(module, "record") as log:
            obj = cls(seed).spawn_asset(i=0)
            sample_joints()
        return obj, log.draws
    with cleanup_new_datablocks(), intercept(module, "record") as log:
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


def _is_joint_site(site: str, files: dict[str, str]) -> bool:
    return _parse_site(site, files)[0][0][1] == "sample_joint_parameters"


def _source_line(files: dict[str, str], site: str) -> str:
    frames, _ = _parse_site(site, files)
    filename, _, line, _ = frames[-1]
    text = Path(filename).read_text().splitlines()[line - 1].strip()
    return f"{Path(filename).name}:{line}  {text}"


# ------------------------------------------------------------------ schema


@dataclass
class AutoSchema:
    schema: GeneratorSchema
    sites: dict[str, str]  # param name -> draw site

    @property
    def names(self) -> dict[str, str]:  # draw site -> param name
        return {s: n for n, s in self.sites.items()}


def _fmt(x) -> str:
    return f"{x:.6g}"


def make_schema(name: str, runs: list[list[Draw]]) -> AutoSchema:
    cls, module = generator_module(name)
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
        common = {
            "name": names[site],
            "tier": "nuisance" if _is_joint_site(site, files) else "coarse",
            "doc": _source_line(files, site),
            "conditional": freq < 1.0,
        }
        if freq < 1.0:
            common["doc"] += f"  [reached in {freq:.0%} of builds]"
        if d0.kind == CONTINUOUS:
            lows = [min(d.low, d.high) for d in draws if d.low is not None]
            highs = [max(d.low, d.high) for d in draws if d.high is not None]
            values = [
                v for d in draws for v in (d.value if isinstance(d.value, list) else [d.value])
            ]
            if lows:
                low, high = min(lows), max(highs)
                same = len({(a, b) for a, b in zip(lows, highs)}) == 1
                if not same:
                    prior = f"{d0.fn}(dynamic)"
                elif d0.fn == "normal":  # bounds are loc +- 5 scale
                    loc, scale = (low + high) / 2, (high - low) / 10
                    prior = f"normal({_fmt(loc)}, {_fmt(scale)}), bounded at +-5 sigma"
                else:
                    prior = f"{d0.fn}({_fmt(low)}, {_fmt(high)})"
            else:  # normal: unbounded; use the observed envelope
                low, high = min(values), max(values)
                prior = f"{d0.fn}(observed)"
            fixed = low == high
            if isinstance(d0.value, list):
                sizes = {len(d.value) for d in draws}
                params.append(
                    Vector(
                        **common,
                        fixed=fixed,
                        size=sizes.pop() if len(sizes) == 1 else None,
                        low=low,
                        high=high,
                        prior=prior,
                    )
                )
            else:
                params.append(
                    Continuous(**common, fixed=fixed, low=low, high=high, prior=prior, unit="")
                )
        elif d0.kind == INTEGER and isinstance(d0.value, list):
            sizes = {len(d.value) for d in draws}
            low, high = min(d.low for d in draws), max(d.high for d in draws)
            params.append(
                Vector(
                    **common,
                    fixed=low == high,
                    size=sizes.pop() if len(sizes) == 1 else None,
                    low=low,
                    high=high,
                    prior=f"{d0.fn}({low}, {high + 1}, size)",
                    integer=True,
                )
            )
        elif d0.kind == INTEGER:
            low = min(d.low for d in draws)
            high = max(d.high for d in draws)
            same = len({(d.low, d.high) for d in draws}) == 1
            if d0.fn == "binomial":
                prior = f"binomial(n={high})"
            elif d0.fn.startswith("random_general"):
                prior = f"{d0.fn}({low}..{high})"
            else:
                prior = f"randint({low}, {high + 1})" if same else "randint(dynamic)"
            params.append(
                Integer(**common, fixed=low == high, low=int(low), high=int(high), prior=prior)
            )
        elif d0.kind in (CHOICE, CLASS):
            options = d0.options
            varying = any(d.options != options for d in draws)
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
                if varying:
                    common["doc"] += "  [registry depends on earlier draws]"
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
                if varying:
                    common["doc"] += "  [options depend on earlier draws]"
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
                        prior=f"{d0.fn}(observed)",
                        unit="",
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
    schema = GeneratorSchema(
        name=name,
        infinigen_class=f"{cls.__module__}.{cls.__name__}",
        params=tuple(params),
        derived=("Everything computed from draws inside the generator.",),
        seed_controlled=("Material shader parameters (draws made outside the generator file).",),
        notes=(
            (
                f"Auto-generated by real2proc.procgen.autoschema from {n_runs} native builds; "
                "tiers are provisional (joint dynamics -> nuisance, everything else -> coarse)."
            ),
        ),
    )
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
