"""The adapter between schema params and Infinigen sim generators: draw record / replay.

A generator's params are its random draws, named by its schema (``procgen.autoschema``,
``procgen/schemas/<name>.json``). Building replays them: every draw site in the
generator's files returns its param value instead of sampling, so geometry is a pure
function of params. Randomness outside those files (material shader internals) follows
the seed and only affects appearance.
"""

from __future__ import annotations

import numpy as np

from real2proc.procgen import autoschema
from real2proc.procgen.draws import intercept
from real2proc.procgen.schema import Categorical


class UnknownDrawError(KeyError):
    """A build reached a draw site the schema does not know (rare branch not seen when
    the schema was generated): regenerate the schema with more seeds."""


class Adapter:
    def __init__(self, name: str):
        auto = autoschema.load(name)
        self.name = name
        self.schema = auto.schema
        self._site_of = auto.sites
        self._name_of = {s: n for n, s in auto.sites.items()}
        self._fixed = {p.name: _fixed_value(p) for p in self.schema.params if p.fixed}

    @property
    def factory_class(self):
        """The Infinigen sim factory class (holds export options / exclusions)."""
        return autoschema.generator_module(self.name)[0]

    @property
    def module(self):
        """Module (or list of modules) whose draws are params."""
        return autoschema.generator_module(self.name)[1]

    # params <-> draw values

    def params_from_draws(self, draws) -> dict:
        params = {}
        for d in draws:
            if d.site not in self._name_of:
                raise UnknownDrawError(f"{self.name}: draw site {d.site!r} not in schema")
            params[self._name_of[d.site]] = d.value
        return params

    def draw_values(self, params: dict) -> dict:
        return {self._site_of[n]: v for n, v in {**self._fixed, **params}.items()}

    # building

    def sample(self, rng: np.random.Generator) -> dict:
        """Infinigen's own prior: a recorded native build (needs bpy)."""
        last = None
        for _ in range(5):
            try:
                _, draws = autoschema.record_build(self.name, int(rng.integers(0, 2**31 - 1)))
                return self.params_from_draws(draws)
            except UnknownDrawError as e:
                last = e
        raise last

    def make_factory(self, params: dict, seed: int):
        """An AssetFactory look-alike whose ``spawn_asset`` builds exactly ``params``."""
        return _ReplayFactory(self, self.draw_values(params), seed)

    def joint_params(self, params: dict) -> dict:
        """Joint dynamics in the form of ``factory_class.sample_joint_parameters()``."""
        with intercept(self.module, "replay", self.draw_values(params)):
            try:
                return self.factory_class.sample_joint_parameters()
            except KeyError as e:
                raise self._missing(e) from None

    def native_build(self, seed: int):
        """Build with Infinigen's own sampler; return (obj, the params it used)."""
        obj, draws = autoschema.record_build(self.name, seed, keep_object=True)
        return obj, self.params_from_draws(draws)

    def _missing(self, err: KeyError) -> KeyError:
        site = str(err).split("'")[1] if "'" in str(err) else str(err)
        name = self._name_of.get(site)
        if name is None:
            return UnknownDrawError(f"{self.name}: build reached unknown draw site {site!r}")
        return KeyError(f"{self.name}: missing value for conditional param {name!r}")


class _ReplayFactory:
    def __init__(self, adapter: Adapter, values: dict, seed: int):
        self.adapter, self.values, self.seed = adapter, values, seed

    def spawn_asset(self, **kwargs):
        a = self.adapter
        with intercept(a.module, "replay", self.values):
            try:
                return a.factory_class(self.seed).spawn_asset(**kwargs)
            except KeyError as e:
                raise a._missing(e) from None


def _fixed_value(p):
    if isinstance(p, Categorical):
        return next(c for c, w in zip(p.choices, p.weights) if w > 0)
    return p.low
