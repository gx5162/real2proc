"""An Infinigen generator (sim object or static asset) driven by explicit parameters.

    from real2proc.procgen.generator import get_generator

    gen = get_generator("drawer")
    params = gen.sample(np.random.default_rng(0))   # or a model's prediction
    params["size[1]"] = 1.2
    obj = gen.build(params, seed=0)                  # bpy object

A generator's params are its random draws, named by its schema
(``procgen/schemas/<name>.json``, made by ``procgen.autoschema``). ``build`` replays
them: every draw site in the generator's files returns its param value instead of
sampling, so geometry is a pure function of params. Randomness outside those files
(material shader internals) follows ``seed`` and only affects appearance.
"""

from __future__ import annotations

import numpy as np

from real2proc.procgen import autoschema
from real2proc.procgen.draws import intercept
from real2proc.procgen.schema import Categorical, available


class UnknownDrawError(KeyError):
    """A build reached a draw site the schema does not know (rare branch not seen when
    the schema was generated): regenerate the schema with more seeds."""


class Generator:
    def __init__(self, name: str):
        auto = autoschema.load(name)
        self.name = name
        self.schema = auto.schema
        self._site_of = auto.sites
        self._name_of = {s: n for n, s in auto.sites.items()}
        self._fixed = {p.name: _fixed_value(p) for p in self.schema.params if p.fixed}

    def __repr__(self) -> str:
        return f"Generator({self.name!r})"

    @property
    def static(self) -> bool:
        """No joints: one of Infinigen's static indoor assets (autoschema.STATIC_GENERATORS)."""
        return autoschema.is_static(self.name)

    @property
    def factory_class(self):
        """The Infinigen factory class (a sim factory holds export options / exclusions)."""
        return autoschema.generator_module(self.name)[0]

    @property
    def module(self):
        """Module (or list of modules) whose draws are params."""
        return autoschema.generator_module(self.name)[1]

    # ---- sampling / building

    def sample(self, rng: np.random.Generator) -> dict:
        """Params from Infinigen's own prior: a recorded native build (needs bpy)."""
        last = None
        for _ in range(5):
            try:
                _, draws = autoschema.record_build(self.name, int(rng.integers(0, 2**31 - 1)))
                params = self.params_from_draws(draws)
                self.schema.validate(params)
                return params
            except UnknownDrawError as e:
                last = e
        raise last

    def build(self, params: dict, seed: int = 0):
        """Build one asset with exactly ``params``; returns the bpy object."""
        from infinigen.core.util.math import FixedSeed

        self.schema.validate(params)
        # same RNG state as autoschema.record_build, so the appearance matches too
        with FixedSeed(seed), intercept(self.module, "replay", self.draw_values(params)):
            try:
                return self.factory_class(seed).spawn_asset(i=0)
            except KeyError as e:
                raise self._missing(e) from None

    def joint_params(self, params: dict) -> dict:
        """Joint dynamics in the form of ``factory_class.sample_joint_parameters()``;
        {} for a static generator."""
        if self.static:
            return {}
        with intercept(self.module, "replay", self.draw_values(params)):
            try:
                return self.factory_class.sample_joint_parameters()
            except KeyError as e:
                raise self._missing(e) from None

    def native_build(self, seed: int):
        """Build with Infinigen's own sampler; return (obj, the params it used)."""
        obj, draws = autoschema.record_build(self.name, seed, keep_object=True)
        return obj, self.params_from_draws(draws)

    # ---- params <-> draw values

    def params_from_draws(self, draws) -> dict:
        params = {}
        for d in draws:
            if d.site not in self._name_of:
                raise UnknownDrawError(f"{self.name}: draw site {d.site!r} not in schema")
            params[self._name_of[d.site]] = d.value
        return params

    def draw_values(self, params: dict) -> dict:
        return {self._site_of[n]: v for n, v in {**self._fixed, **params}.items()}

    def _missing(self, err: KeyError) -> KeyError:
        site = str(err).split("'")[1] if "'" in str(err) else str(err)
        name = self._name_of.get(site)
        if name is None:
            return UnknownDrawError(f"{self.name}: build reached unknown draw site {site!r}")
        return KeyError(f"{self.name}: missing value for conditional param {name!r}")


def _fixed_value(p):
    if isinstance(p, Categorical):
        return next(c for c, w in zip(p.choices, p.weights) if w > 0)
    return p.low


GENERATORS: dict[str, Generator] = {n: Generator(n) for n in available()}


def get_generator(name: str) -> Generator:
    try:
        return GENERATORS[name]
    except KeyError:
        raise KeyError(f"no generator {name!r}; available: {sorted(GENERATORS)}") from None
