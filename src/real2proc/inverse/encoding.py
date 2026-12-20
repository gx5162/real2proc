"""Parameter encoding: a generator's params <-> a fixed-length vector in [-1, 1].

    enc = ParamEncoding(SCHEMAS["drawer"])
    x, mask = enc.encode(params)      # float32 [enc.dim], float32 [enc.dim]
    params = enc.decode(x)            # valid params for Generator.build

Continuous: 1 scaled value; Integer: one-hot (+1 / -1) if <= ONEHOT_MAX values, else 1
scaled value; Categorical: one-hot; Vector: ``size`` (or ``max_size``) scaled values;
fixed params: no slots. ``mask`` is 0 for unreached conditional params and vector
padding (mask the loss with it). ``decode`` outputs every non-fixed param (a build
ignores draws it does not reach) and clips to the schema bounds, so any vector is valid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from real2proc.procgen.schema import (
    Categorical,
    Continuous,
    GeneratorSchema,
    Integer,
    Param,
    Vector,
)

# integer params with at most this many values are one-hot encoded
ONEHOT_MAX = 12


@dataclass(frozen=True)
class Slot:
    """Where one param lives in the vector."""

    name: str
    kind: str  # "scalar" | "onehot" | "vector"
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


class ParamEncoding:
    def __init__(self, schema: GeneratorSchema):
        self.schema = schema
        self.slots: list[Slot] = []
        self._params: dict[str, Param] = {}
        i = 0
        for p in schema.params:
            if p.fixed:
                continue
            kind, n = _layout(p)
            self.slots.append(Slot(p.name, kind, i, i + n))
            self._params[p.name] = p
            i += n
        self.dim = i

    def __repr__(self) -> str:
        return f"ParamEncoding({self.schema.name!r}, {len(self.slots)} params, dim={self.dim})"

    @property
    def fingerprint(self) -> str:
        """Hash of the schema and the vector layout. Stored next to encoded data, so a
        changed schema or encoding is detected instead of silently misread."""
        import hashlib
        import json

        key = json.dumps(
            [self.schema.to_dict(), [(s.name, s.kind, s.start, s.stop) for s in self.slots]],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha1(key.encode()).hexdigest()[:16]

    def encode(self, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """-> (x, mask), both float32 [dim]. Fixed params in ``params`` are ignored."""
        known = {p.name for p in self.schema.params}
        unknown = set(params) - known
        if unknown:
            raise KeyError(f"{self.schema.name}: unknown params {sorted(unknown)}")
        x = np.zeros(self.dim, dtype=np.float32)
        mask = np.zeros(self.dim, dtype=np.float32)
        for s in self.slots:
            p = self._params[s.name]
            if s.name not in params:
                if not p.conditional:
                    raise KeyError(f"{self.schema.name}: missing param {s.name!r}")
                continue
            values, m = _encode(p, params[s.name], s.size)
            x[s.start : s.stop] = values
            mask[s.start : s.stop] = m
        return x, mask

    def decode(self, x: np.ndarray) -> dict:
        """Params (all non-fixed ones, conditional included) from a vector [dim]."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {x.shape}")
        return {s.name: _decode(self._params[s.name], x[s.start : s.stop]) for s in self.slots}


# ------------------------------------------------------------------ per param type


def _layout(p: Param) -> tuple[str, int]:
    if isinstance(p, Continuous):
        return "scalar", 1
    if isinstance(p, Integer):
        n = p.high - p.low + 1
        return ("onehot", n) if n <= ONEHOT_MAX else ("scalar", 1)
    if isinstance(p, Categorical):
        return "onehot", len(p.choices)
    if isinstance(p, Vector):
        return "vector", p.size if p.size is not None else p.max_size
    raise TypeError(f"unsupported param type {type(p).__name__} ({p.name})")


def _scale(v, low, high):
    return 2.0 * (np.asarray(v, dtype=np.float64) - low) / (high - low) - 1.0


def _unscale(x, low, high):
    return (np.clip(x, -1.0, 1.0) + 1.0) / 2.0 * (high - low) + low


def _onehot(i: int, n: int) -> np.ndarray:
    out = -np.ones(n)
    out[i] = 1.0
    return out


def _encode(p: Param, v, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(values [n], mask [n]) for a present param."""
    ones = np.ones(n)
    if isinstance(p, Continuous):
        return _scale([v], p.low, p.high), ones
    if isinstance(p, Integer):
        if n == 1:
            return _scale([v], p.low, p.high), ones
        return _onehot(int(v) - p.low, n), ones
    if isinstance(p, Categorical):
        return _onehot(_choice_index(p, v), n), ones
    if isinstance(p, Vector):
        v = list(v)[:n]
        values, mask = np.zeros(n), np.zeros(n)
        values[: len(v)] = _scale(v, p.low, p.high)
        mask[: len(v)] = 1.0
        return values, mask
    raise TypeError(type(p).__name__)


def _decode(p: Param, x: np.ndarray):
    if isinstance(p, Continuous):
        return float(_unscale(x[0], p.low, p.high))
    if isinstance(p, Integer):
        if len(x) == 1:
            return int(np.clip(round(float(_unscale(x[0], p.low, p.high))), p.low, p.high))
        return p.low + int(np.argmax(x))
    if isinstance(p, Categorical):
        return p.choices[int(np.argmax(x))]
    if isinstance(p, Vector):
        values = _unscale(x, p.low, p.high)
        if p.integer:
            return [int(np.clip(round(float(v)), p.low, p.high)) for v in values]
        return [float(v) for v in values]
    raise TypeError(type(p).__name__)


def _choice_index(p: Categorical, v) -> int:
    for i, c in enumerate(p.choices):
        if c == v or (isinstance(c, tuple) and isinstance(v, list) and list(c) == v):
            return i
    raise ValueError(f"{p.name}: {v!r} not among {p.choices}")
