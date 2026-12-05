"""Record / replay the random draws a generator module makes.

Infinigen's transpiled sim generators sample their parameters with numpy.random
functions imported into the generator module (``uniform``, ``randint``, ``U``, ``RI``,
``choice``, ``np.random.*``) and ``weighted_sample`` for material classes. Inside
``intercept(module, ...)`` those module globals are replaced by wrappers, so every draw
made *by code in that file* (``sample_parameters``, its helpers, ``__init__``,
``create_asset``, ``sample_joint_parameters``) goes through a ``DrawLog``:

- ``record``: call the real function (Infinigen's own RNG / seed) and log the value;
- ``replay``: return a given value instead, so the build is a pure function of them.
  The real function is still called (result discarded) so the RNG advances exactly as
  when recording.

Draws made by other files (material shaders, node-graph helpers) are untouched; that is
appearance randomness controlled by the seed. Because replay keeps the RNG stream in
step, replaying a recording under its seed reproduces the appearance as well (params
from a model may take other branches, after which the stream differs).

Each draw is identified by its *site*: the chain of (function, line, column) frames in
the generator file from the outermost to the call itself, plus ``#k`` when the same
site fires more than once in one build (loops). Sites are stable for a pinned Infinigen.
"""

from __future__ import annotations

import ast
import functools
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

# kinds of draw
CONTINUOUS = "continuous"  # uniform / normal / rand / log_uniform
INTEGER = "integer"  # randint
CHOICE = "choice"  # np.random.choice / choice: value = index into the options
CLASS = "class"  # weighted_sample: value = class name
VALUE = "value"  # random_general specs without simple bounds: value stored as is


@dataclass
class Draw:
    site: str
    kind: str
    value: Any  # JSON-able: float, int, str, or list of floats
    low: float | None = None  # sampling bounds at this call (continuous / integer)
    high: float | None = None
    options: list | None = None  # CHOICE: printable options; CLASS: class names
    weights: list | None = None
    fn: str = ""


@dataclass
class DrawLog:
    mode: str  # "record" | "replay"
    values: dict = field(default_factory=dict)  # replay input
    draws: list[Draw] = field(default_factory=list)
    _counts: dict = field(default_factory=dict)

    def as_values(self) -> dict:
        return {d.site: d.value for d in self.draws}

    def unused(self) -> set:
        return set(self.values) - {d.site for d in self.draws}


def site_prefixes(modules: list) -> dict[str, str]:
    """filename -> site prefix: "" for a single module, else "<stem>|", or
    "<dir>.<stem>|" for files sharing a stem (e.g. sim_objects/cabinet.py and
    shelves/cabinet.py)."""
    if len(modules) == 1:
        return {modules[0].__file__: ""}
    stems = [Path(m.__file__).stem for m in modules]
    out = {}
    for m, stem in zip(modules, stems):
        if stems.count(stem) > 1:
            stem = f"{Path(m.__file__).parent.name}.{stem}"
        out[m.__file__] = f"{stem}|"
    return out


# (intercepted files -> site prefix, log); innermost last. See site_prefixes.
_ACTIVE: list[tuple[dict[str, str], DrawLog]] = []


def _site(files: dict[str, str]) -> str:
    """Chain of frames in the intercepted files: 'func:line:col>...' (outer first).

    Frames that are ``super(...).method(...)`` calls are left out: they are inheritance
    plumbing, and keeping them would give one draw a different site per subclass
    (e.g. the door width once per door type).
    """
    frames = []
    f = sys._getframe(1)
    while f is not None:
        code = f.f_code
        prefix = files.get(code.co_filename)
        if prefix is not None:
            pos = _position(f)
            if pos not in _super_calls(code.co_filename) or not frames:
                frames.append(f"{prefix}{code.co_name}:{pos[0]}:{pos[1]}")
        f = f.f_back
    return ">".join(reversed(frames))


@functools.cache
def _super_calls(filename: str) -> frozenset:
    """(line, col) of every ``super(...).x(...)`` / ``super().x(...)`` call in a file."""
    tree = ast.parse(Path(filename).read_text())
    out = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        ):
            out.add((node.lineno, node.col_offset))
    return frozenset(out)


def _position(frame) -> tuple[int, int]:
    lineno, _, col, _ = list(frame.f_code.co_positions())[frame.f_lasti // 2]
    return lineno or frame.f_lineno, col or 0


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _printable(option) -> Any:
    if isinstance(option, type):
        return option.__name__
    option = _jsonable(option)
    if isinstance(option, (int, float, str, bool)) or option is None:
        return option
    if isinstance(option, (list, tuple)):
        return [_printable(o) for o in option]
    return repr(option)


def _caller_file() -> str:
    """Filename of the first frame above the wrapper(s) that is not in this file."""
    f = sys._getframe(2)
    while f is not None and f.f_code.co_filename == __file__:
        f = f.f_back
    return f.f_code.co_filename if f is not None else ""


def _make_wrapper(fn, kind: str, name: str):
    """Wrap a random function; calls made from an intercepted module file are logged,
    all other calls pass straight through."""

    def wrapper(*args, **kwargs):
        active = _active_for(_caller_file())
        if active is None:
            return fn(*args, **kwargs)
        files, log = active
        site = _site(files)
        k = log._counts.get(site, 0)
        log._counts[site] = k + 1
        if k:
            site = f"{site}#{k}"
        return _draw(log, site, kind, name, fn, args, kwargs)

    wrapper.__wrapped__ = fn
    wrapper.__name__ = getattr(fn, "__name__", name)
    wrapper._real2proc_draw = True
    return wrapper


def _active_for(filename: str):
    for files, log in reversed(_ACTIVE):
        if filename in files:
            return files, log
    return None


def _bounds(name, args, kwargs):
    if name in ("uniform",):
        low = kwargs.get("low", args[0] if len(args) > 0 else 0.0)
        high = kwargs.get("high", args[1] if len(args) > 1 else 1.0)
        return float(low), float(high)
    if name == "randint":
        low = kwargs.get("low", args[0] if args else 0)
        high = kwargs.get("high", args[1] if len(args) > 1 else None)
        if high is None:
            low, high = 0, low
        return int(low), int(high) - 1  # inclusive
    if name == "binomial":
        n = kwargs.get("n", args[0] if args else None)
        return 0, int(n)
    if name == "normal":  # +-5 sigma
        loc = float(kwargs.get("loc", args[0] if args else 0.0))
        scale = float(kwargs.get("scale", args[1] if len(args) > 1 else 1.0))
        return loc - 5 * abs(scale), loc + 5 * abs(scale)
    if name in ("rand", "random"):
        return 0.0, 1.0
    if name == "log_uniform":
        return float(args[0]), float(args[1])
    if name == "clip_gaussian":
        return float(kwargs.get("min", args[2])), float(kwargs.get("max", args[3]))
    return None, None  # normal etc.: unbounded


def _general_kind(spec):
    """(kind, low, high) for an infinigen random_general spec tuple."""
    func, *a = spec
    if func in ("uniform", "log_uniform", "power_uniform"):
        lo, hi = float(a[0]), float(a[1])
        if func == "power_uniform":
            lo, hi = 10**lo, 10**hi
        return CONTINUOUS, min(lo, hi), max(lo, hi)
    if func == "clip_gaussian":  # (mean, std, min, max)
        return CONTINUOUS, float(a[2]), float(a[3])
    if func == "normal":
        return CONTINUOUS, None, None
    if func == "discrete_uniform":
        return INTEGER, int(a[0]), int(a[1])
    if func in ("bool", "bern"):
        return INTEGER, 0, 1
    if func in ("cat", "categorical"):
        return INTEGER, 0, len(a) - 1
    return VALUE, None, None


def _draw(log: DrawLog, site, kind, name, fn, args, kwargs):
    if name == "random_general":
        spec = args[0] if args else kwargs["var"]
        if not isinstance(spec, (tuple, list)):
            return fn(*args, **kwargs)  # a constant, not a draw
        kind, low, high = _general_kind(spec)
        return _finish(log, site, kind, f"random_general.{spec[0]}", fn, args, kwargs, low, high)
    low, high = _bounds(name, args, kwargs)
    return _finish(log, site, kind, name, fn, args, kwargs, low, high)


def _finish(log: DrawLog, site, kind, name, fn, args, kwargs, low, high):
    options = weights = None
    if kind == CHOICE:
        a = kwargs.get("a", args[0] if args else None)
        opts = list(range(a)) if isinstance(a, (int, np.integer)) else list(a)
        if kwargs.get("size", args[1] if len(args) > 1 else None) is not None:
            raise NotImplementedError(f"choice with size at {site}")
        p = kwargs.get("p", args[3] if len(args) > 3 else None)
        options = [_printable(o) for o in opts]
        weights = None if p is None else [float(w) for w in p]
    elif kind == CLASS:
        reg = list(args[0] if args else kwargs["reg"])
        opts = [c for c, _ in reg]
        options = [_printable(c) for c in opts]
        weights = [float(w) for _, w in reg]
        if not all(isinstance(c, type) for c in opts):
            kind = CHOICE  # weighted_sample over plain values: record the index

    if log.mode == "record":
        result = fn(*args, **kwargs)
        if kind == CHOICE:
            value = _index_of(opts, result)
        elif kind == CLASS:
            value = result.__name__
        else:
            value = _jsonable(result)
    else:
        if site not in log.values:
            raise KeyError(f"no value for draw {site!r} ({name})")
        # Replayed values may come from a model rather than a recording, so they are fit
        # to what this call can take (options and sizes can depend on earlier draws);
        # the log records the value actually used.
        value = log.values[site]
        # Still make the real draw (result discarded) so the global RNG advances as in
        # the recorded build: draws by other files after this one (material shaders)
        # then see the same stream, so params + seed reproduce the appearance too.
        fn(*args, **kwargs)
        if kind == CHOICE:
            value = min(max(int(value), 0), len(opts) - 1)
            result = opts[value]
        elif kind == CLASS:
            matches = [c for c in opts if c.__name__ == value]
            if not matches:  # class not offered by this call's registry: most likely one
                matches = [opts[int(np.argmax(weights))]]
                value = matches[0].__name__
            result = matches[0]
        elif isinstance(value, list):
            size = _size_arg(name, args, kwargs)
            if isinstance(size, (int, np.integer)) and len(value) != size:
                value = (value + value[-1:] * int(size))[: int(size)]  # cut, or pad
            result = np.array(value)
        else:
            result = value
    log.draws.append(Draw(site, kind, value, low, high, options, weights, name))
    return result


def _size_arg(name: str, args, kwargs):
    """The ``size`` argument of a numpy sampling call (third positional argument for
    uniform / normal / randint / binomial)."""
    if name in ("uniform", "normal", "randint", "binomial"):
        return kwargs.get("size", args[2] if len(args) > 2 else None)
    return None


def _index_of(options, result) -> int:
    for i, o in enumerate(options):
        if o is result:
            return i
    for i, o in enumerate(options):
        try:
            if np.array_equal(np.asarray(o, dtype=object), np.asarray(result, dtype=object)):
                return i
        except (TypeError, ValueError):
            if o == result:
                return i
    raise ValueError(f"choice result {result!r} not among options")


# numpy.random functions we intercept, and their kind
_NP_FUNCS = {
    "uniform": CONTINUOUS,
    "normal": CONTINUOUS,
    "rand": CONTINUOUS,
    "random": CONTINUOUS,
    "randint": INTEGER,
    "binomial": INTEGER,
    "choice": CHOICE,
}
_INFINIGEN_FUNCS = {
    "weighted_sample": CLASS,
    "log_uniform": CONTINUOUS,
    "clip_gaussian": CONTINUOUS,  # (mean, std, min, max): a loop of normals, one param
    "random_general": VALUE,  # kind refined per spec in _draw
}


@contextmanager
def intercept(
    module: ModuleType | list[ModuleType], mode: str = "record", values: dict | None = None
):
    """Route the random draws made by ``module``'s code (or several modules') through a
    DrawLog.

    Patches the functions on ``numpy.random`` and ``infinigen.core.util.random`` (so
    local imports and ``np.random.x`` are covered) and the module's own globals bound to
    them (``from numpy.random import uniform as U``). Wrappers only log calls whose
    caller is in ``module``'s file.
    """
    from infinigen.core.util import random as irandom

    if mode not in ("record", "replay"):
        raise ValueError(mode)
    log = DrawLog(mode, dict(values or {}))
    saved: list[tuple[object, str, object]] = []

    def patch(owner, attr, new):
        saved.append((owner, attr, getattr(owner, attr)))
        setattr(owner, attr, new)

    originals = {}
    for owner, table in ((np.random, _NP_FUNCS), (irandom, _INFINIGEN_FUNCS)):
        for name, kind in table.items():
            fn = getattr(owner, name)
            wrapped = _make_wrapper(fn, kind, name)
            originals[id(fn)] = wrapped
            patch(owner, name, wrapped)
    modules = module if isinstance(module, list) else [module]
    for mod in modules:
        for gname, value in list(vars(mod).items()):
            if id(value) in originals:
                patch(mod, gname, originals[id(value)])
    files = site_prefixes(modules)
    _ACTIVE.append((files, log))
    try:
        yield log
    finally:
        _ACTIVE.pop()
        for owner, attr, value in reversed(saved):
            setattr(owner, attr, value)
