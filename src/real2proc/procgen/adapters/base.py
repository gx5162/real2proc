"""Shared adapter interface between schema-space params and Infinigen factories."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cache

import numpy as np

from real2proc.procgen.schema import GeneratorSchema


class Adapter(ABC):
    """Maps one generator's schema params onto its Infinigen factory.

    Subclasses must not sample anything inside ``configure``: every value the build
    needs comes from ``params`` (or from a fixed default for inactive params), so
    geometry is a pure function of ``params``. Only appearance randomness inside
    material shaders is left to the seed.
    """

    schema: GeneratorSchema

    @abstractmethod
    def sample(self, rng: np.random.Generator) -> dict:
        """Draw schema params from (our reimplementation of) Infinigen's prior."""

    @abstractmethod
    def make_factory(self, params: dict, seed: int):
        """Return an Infinigen AssetFactory that builds exactly ``params``."""

    @property
    @abstractmethod
    def factory_class(self):
        """The Infinigen sim factory class (holds export options / exclusions)."""

    @abstractmethod
    def joint_params(self, params: dict) -> dict:
        """Joint dynamics in the form of ``factory_class.sample_joint_parameters()``."""

    @abstractmethod
    def native_build(self, seed: int):
        """Build with Infinigen's own sampler; return (obj, schema params it used).

        For tests: rebuilding the returned params with ``make_factory`` must give the
        same geometry as the native object.
        """


@cache
def material_classes(registry_name: str) -> dict:
    """Class-name -> material class for an Infinigen material_assignments registry."""
    from infinigen.assets.composition import material_assignments

    return {cls.__name__: cls for cls, _ in getattr(material_assignments, registry_name)}


def make_material(registry_name: str, class_name: str):
    """Instantiate a material by class name (shader randomness follows the global seed)."""
    return material_classes(registry_name)[class_name]()()


def registry_weights(registry_name: str) -> dict[str, float]:
    from infinigen.assets.composition import material_assignments

    return {cls.__name__: float(w) for cls, w in getattr(material_assignments, registry_name)}
