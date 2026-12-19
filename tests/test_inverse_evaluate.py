"""Per-parameter skill (inverse.evaluate)."""

import numpy as np
import pytest

from real2proc.inverse.encoding import ParamEncoding
from real2proc.inverse.evaluate import slot_skill, summarize
from real2proc.procgen.schema import SCHEMAS


def _sample(enc, rng):
    """Params from a uniform draw over the schema's ranges."""
    return enc.decode(rng.uniform(-1, 1, enc.dim))


def test_slot_skill():
    enc = ParamEncoding(SCHEMAS["drawer"])
    rng = np.random.default_rng(0)
    x = np.stack([enc.encode(_sample(enc, rng))[0] for _ in range(200)])
    mask = np.ones_like(x)
    exact = np.repeat(x[:, None], 3, axis=1)
    rows = slot_skill(enc, exact, x, mask, x, mask)
    assert {r["name"] for r in rows} == {s.name for s in enc.slots if enc.predicted[s.start]}
    assert all(r["skill"] == pytest.approx(1.0) for r in rows)
    assert summarize(rows)["skill"] == pytest.approx(1.0)
    # a model that ignores the image (samples other objects): no skill
    blind = x[rng.integers(0, len(x), (200, 8))]
    rows = slot_skill(enc, blind, x, mask, x, mask)
    s = summarize(rows)
    assert abs(s["skill"]) < 0.25 and s["skill_gt_0.3"] == 0
    # a slot defined for too few objects is left out
    few = mask.copy()
    few[3:, enc.slots[0].start] = 0
    assert len(slot_skill(enc, exact, x, few, x, mask)) == len(rows) - 1
    assert summarize([]) == {"slots": 0, "skill": 0.0, "skill_gt_0.3": 0, "skill_lt_0.05": 0}
