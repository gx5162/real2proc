"""Text prompts for SAM 3 and the generator each one votes for."""

from __future__ import annotations

from dataclasses import dataclass

from real2proc.procgen.schema import SCHEMAS

IGNORE = "ignore"


@dataclass(frozen=True)
class Vocabulary:
    to_generator: dict[str, str]  # prompt -> generator name or IGNORE

    @classmethod
    def from_config(cls, cfg: dict) -> Vocabulary:
        """From the ``prompts`` / ``ignore`` sections of configs/instances.yaml."""
        prompts = cfg.get("prompts") or {}
        unknown = sorted(set(prompts) - set(SCHEMAS))
        if unknown:
            raise ValueError(f"unknown generators {unknown}; known: {sorted(SCHEMAS)}")
        pairs = [(p, g) for g, ps in prompts.items() for p in ps or []]
        pairs += [(p, IGNORE) for p in cfg.get("ignore") or []]
        to_generator: dict[str, str] = {}
        for p, g in pairs:
            key = p.strip().lower()
            if not key:
                raise ValueError(f"empty prompt for {g}")
            if key in to_generator:
                raise ValueError(f"prompt {key!r} listed twice ({to_generator[key]} and {g})")
            to_generator[key] = g
        if not any(g != IGNORE for g in to_generator.values()):
            raise ValueError("no prompts for any generator")
        return cls(to_generator)

    @property
    def prompts(self) -> list[str]:
        return list(self.to_generator)

    @property
    def generators(self) -> list[str]:
        return sorted({g for g in self.to_generator.values() if g != IGNORE})

    def generator(self, prompt: str) -> str:
        return self.to_generator[prompt.strip().lower()]
