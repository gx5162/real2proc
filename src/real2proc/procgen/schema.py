"""Parameter schema types for Infinigen generators.

A schema lists every input a generator needs to build one asset deterministically (its
random draws, see ``procgen.autoschema``), with its type, valid range, prior (how
Infinigen samples it), and a tier:

- ``coarse``:   visible in an RGB video; the inverse model (stage C) must predict it.
- ``fine``:     mm-to-cm detail; predicted with low priority or left to C3 refinement.
- ``nuisance``: not observable; sampled from the prior at build time, never predicted.

Values Infinigen computes from other parameters (overall width, number of doors, hinge
positions, ...) are not parameters.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from functools import cache
from pathlib import Path
from typing import Any, Literal

Tier = Literal["coarse", "fine", "nuisance"]


@dataclass(frozen=True)
class Param:
    name: str
    tier: Tier
    doc: str
    # Name of a boolean / int param this one depends on, and the condition, e.g.
    # active_if=("n_cells", ">=5"). Inactive params are ignored by the builder.
    active_if: tuple[str, str] | None = field(default=None, kw_only=True)
    # Only needed on some code paths (auto schemas: the draw is not reached by every
    # build); may be omitted, the builder fails if a build needs it and it is missing.
    conditional: bool = field(default=False, kw_only=True)
    # Takes a single value under the prior (e.g. Infinigen's randint(0, 1)); may be
    # omitted, the builder fills it in. Never predicted.
    fixed: bool = field(default=False, kw_only=True)


@dataclass(frozen=True)
class Continuous(Param):
    low: float
    high: float
    prior: str  # human-readable description of Infinigen's sampling distribution
    unit: str = "m"


@dataclass(frozen=True)
class Integer(Param):
    low: int  # inclusive
    high: int  # inclusive
    prior: str


@dataclass(frozen=True)
class Categorical(Param):
    choices: tuple[Any, ...]  # the values params hold (class names, or option indices)
    weights: tuple[float, ...]  # relative prior weights (Infinigen registries use these)
    labels: tuple[str, ...] = ()  # printable option values when choices are indices

    @property
    def probs(self) -> tuple[float, ...]:
        total = sum(self.weights)
        return tuple(w / total for w in self.weights)


@dataclass(frozen=True)
class Vector(Param):
    """Vector of values from one draw with numpy ``size=n``; ``size=None`` when the
    length depends on other draws. ``integer`` for randint vectors."""

    size: int | None
    low: float
    high: float
    prior: str
    unit: str = ""
    integer: bool = False


PARAM_TYPES = {c.__name__: c for c in (Continuous, Integer, Categorical, Vector)}


@dataclass(frozen=True)
class GeneratorSchema:
    name: str  # key in Infinigen's sim OBJECT_CLASS_MAP
    infinigen_class: str
    params: tuple[Param, ...]
    derived: tuple[str, ...]  # values Infinigen computes from params; never predicted
    seed_controlled: tuple[str, ...]  # randomness that can only be set via the seed
    notes: tuple[str, ...] = ()

    def by_tier(self, tier: Tier) -> list[Param]:
        return [p for p in self.params if p.tier == tier]

    def __getitem__(self, name: str) -> Param:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(name)

    def active(self, params: dict) -> list[Param]:
        """Params that are active given the values of their controlling params."""
        return [p for p in self.params if is_active(p, params)]

    def validate(self, params: dict) -> None:
        """Raise ValueError unless ``params`` has a valid value for every active param.

        Inactive params may be present or absent; unknown keys are an error. Conditional
        and fixed params may be absent.
        """
        errors = []
        known = {p.name for p in self.params}
        for key in params:
            if key not in known:
                errors.append(f"unknown param {key!r}")
        for p in self.active(params):
            if p.name not in params:
                if not (p.conditional or p.fixed):
                    errors.append(f"missing {p.name!r}")
                continue
            err = _check_value(p, params[p.name])
            if err:
                errors.append(f"{p.name}: {err}")
        if errors:
            raise ValueError(f"invalid {self.name} params: " + "; ".join(errors))

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "params"}
        d["params"] = [{"type": type(p).__name__, **asdict(p)} for p in self.params]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> GeneratorSchema:
        params = []
        for raw in d["params"]:
            raw = dict(raw)
            ptype = PARAM_TYPES[raw.pop("type")]
            for k, v in raw.items():
                if isinstance(v, list):
                    raw[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
            params.append(ptype(**raw))
        rest = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k != "params"}
        return cls(params=tuple(params), **rest)


def is_active(p: Param, params: dict) -> bool:
    if p.active_if is None:
        return True
    ctrl, cond = p.active_if
    value = params.get(ctrl)
    if value is None:
        return False
    if cond == "true":
        return bool(value) is True
    if cond == "false":
        return bool(value) is False
    for op in (">=", "<=", "=="):
        if cond.startswith(op):
            rhs = float(cond[len(op) :])
            return {">=": value >= rhs, "<=": value <= rhs, "==": value == rhs}[op]
    raise ValueError(f"unsupported condition {cond!r} on {p.name}")


def _in_range(x, low, high, eps=1e-9) -> bool:
    return low - eps <= float(x) <= high + eps


def _check_value(p: Param, v) -> str | None:
    if isinstance(p, Continuous):
        if not _in_range(v, p.low, p.high):
            return f"{v} outside [{p.low}, {p.high}]"
    elif isinstance(p, Integer):
        if int(v) != v or not _in_range(v, p.low, p.high):
            return f"{v} not an integer in [{p.low}, {p.high}]"
    elif isinstance(p, Categorical):
        if v not in p.choices:
            return f"{v!r} not in {p.choices}"
    elif isinstance(p, Vector):
        if p.size is not None and len(v) != p.size:
            return f"length {len(v)} != {p.size}"
        if p.integer and any(int(x) != x for x in v):
            return f"non-integer values in {v}"
        bad = [x for x in v if not _in_range(x, p.low, p.high)]
        if bad:
            return f"values {bad} outside [{p.low}, {p.high}]"
    return None


# ---- schema files ---------------------------------------------------------------------
# One JSON file per generator, written by procgen.autoschema:
# procgen/schemas/<name>.json = {"schema": {...}, "sites": {param name -> draw site}}.

SCHEMA_DIR = Path(__file__).parent / "schemas"


def schema_path(name: str) -> Path:
    return SCHEMA_DIR / f"{name}.json"


@cache
def read_schema_file(name: str) -> dict:
    path = schema_path(name)
    if not path.exists():
        raise KeyError(f"no schema file for {name!r} in {SCHEMA_DIR}")
    return json.loads(path.read_text())


def load_schema(name: str) -> GeneratorSchema:
    return GeneratorSchema.from_dict(read_schema_file(name)["schema"])


def available() -> list[str]:
    return sorted(p.stem for p in SCHEMA_DIR.glob("*.json"))


SCHEMAS: dict[str, GeneratorSchema] = {n: load_schema(n) for n in available()}
