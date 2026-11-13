"""Parameter schema types for Infinigen generators.

A schema lists every input a generator needs to build one asset deterministically,
with its type, valid range, prior (how Infinigen samples it), and a tier:

- ``coarse``:   visible in an RGB video; the inverse model (stage C) must predict it.
- ``fine``:     mm-to-cm detail; predicted with low priority or left to C3 refinement.
- ``nuisance``: not observable; sampled from the prior at build time, never predicted.

Values Infinigen computes from other parameters (overall width, number of doors, hinge
positions, ...) are not parameters; they are listed in ``GeneratorSchema.derived``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Tier = Literal["coarse", "fine", "nuisance"]


@dataclass(frozen=True)
class Param:
    name: str
    tier: Tier
    doc: str
    # Name of a boolean / int param this one depends on, and the condition, e.g.
    # active_if=("n_cells", ">=5"). Inactive params are ignored by the builder.
    active_if: tuple[str, str] | None = field(default=None, kw_only=True)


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
    choices: tuple[str, ...]
    weights: tuple[float, ...]  # relative prior weights (Infinigen registries use these)

    @property
    def probs(self) -> tuple[float, ...]:
        total = sum(self.weights)
        return tuple(w / total for w in self.weights)


@dataclass(frozen=True)
class Boolean(Param):
    p_true: float


@dataclass(frozen=True)
class ContinuousList(Param):
    """Variable-length list of continuous values; its length is given by another param."""

    length_param: str
    low: float
    high: float
    prior: str
    unit: str = "m"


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

        Inactive params may be present or absent; unknown keys are an error.
        """
        errors = []
        known = {p.name for p in self.params}
        for key in params:
            if key not in known:
                errors.append(f"unknown param {key!r}")
        for p in self.active(params):
            if p.name not in params:
                errors.append(f"missing {p.name!r}")
                continue
            err = _check_value(p, params[p.name], params)
            if err:
                errors.append(f"{p.name}: {err}")
        if errors:
            raise ValueError(f"invalid {self.name} params: " + "; ".join(errors))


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


def _check_value(p: Param, v, params: dict) -> str | None:
    if isinstance(p, Continuous):
        if not _in_range(v, p.low, p.high):
            return f"{v} outside [{p.low}, {p.high}]"
    elif isinstance(p, Integer):
        if int(v) != v or not _in_range(v, p.low, p.high):
            return f"{v} not an integer in [{p.low}, {p.high}]"
    elif isinstance(p, Boolean):
        if not isinstance(v, bool):
            return f"{v!r} is not a bool"
    elif isinstance(p, Categorical):
        if v not in p.choices:
            return f"{v!r} not in {p.choices}"
    elif isinstance(p, ContinuousList):
        n = params.get(p.length_param)
        if len(v) != n:
            return f"length {len(v)} != {p.length_param}={n}"
        bad = [x for x in v if not _in_range(x, p.low, p.high)]
        if bad:
            return f"values {bad} outside [{p.low}, {p.high}]"
    return None
