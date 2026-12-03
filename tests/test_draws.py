"""Draw record / replay on a synthetic generator module (no Blender build needed)."""

import importlib.util
import textwrap

import numpy as np
import pytest

from real2proc.procgen import autoschema
from real2proc.procgen.draws import CHOICE, CLASS, CONTINUOUS, INTEGER, intercept

SOURCE = """
import numpy as np
from numpy.random import randint, uniform
from numpy.random import uniform as U

from infinigen.core.util.random import random_general as rg
from infinigen.core.util.random import weighted_sample


class Wood: pass
class Metal: pass


def helper():
    return uniform(0.0, 1.0)


class Base:
    def __init__(self):
        self.width = uniform(1.0, 2.0)


class Child(Base):
    def __init__(self):
        super().__init__()


def sample():
    import numpy as local_np  # local imports must be intercepted too

    out = {
        "size": U(0.5, 1.5) * 2,
        "count": randint(1, 4),
        "style": np.random.choice(["a", "b", "c"], p=[0.2, 0.3, 0.5]),
        "local": local_np.random.uniform(-1, 1),
        "material": weighted_sample([(Wood, 1.0), (Metal, 3.0)]),
        "first": helper(),
        "second": helper(),
        "general": rg(("uniform", 3.0, 4.0)),
        "loop": [uniform(0, 1) for _ in range(3)],
        "width": Child().width,
    }
    if uniform() < 0.5:
        out["branch"] = uniform(10, 20)
    return out
"""


@pytest.fixture(scope="module")
def gen(tmp_path_factory):
    path = tmp_path_factory.mktemp("gen") / "fake_generator.py"
    path.write_text(textwrap.dedent(SOURCE))
    spec = importlib.util.spec_from_file_location("fake_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(gen, seed):
    np.random.seed(seed)
    with intercept(gen, "record") as log:
        out = gen.sample()
    return out, log


def test_replay_reproduces_and_ignores_seed(gen):
    for seed in range(20):
        out, log = _record(gen, seed)
        np.random.seed(seed + 1000)  # a different global RNG state
        with intercept(gen, "replay", log.as_values()) as log2:
            again = gen.sample()
        assert again["material"] is out["material"]
        assert {k: v for k, v in again.items() if k != "material"} == {
            k: v for k, v in out.items() if k != "material"
        }
        assert not log2.unused()


def test_replay_advances_the_rng_like_the_recording(gen):
    """Draws made after a replayed build by other files (material shaders) match the
    recorded build's under the same seed."""
    for seed in range(5):
        _, log = _record(gen, seed)
        after_record = np.random.uniform(size=4)  # not from gen's file: passes through
        np.random.seed(seed)
        with intercept(gen, "replay", log.as_values()):
            gen.sample()
        np.testing.assert_array_equal(np.random.uniform(size=4), after_record)


def test_draw_kinds_and_bounds(gen):
    _, log = _record(gen, 0)
    by_fn = {}
    for d in log.draws:
        by_fn.setdefault(d.fn, d)
    assert by_fn["uniform"].kind == CONTINUOUS
    assert by_fn["randint"].kind == INTEGER and (by_fn["randint"].low, by_fn["randint"].high) == (
        1,
        3,
    )
    assert by_fn["choice"].kind == CHOICE and by_fn["choice"].options == ["a", "b", "c"]
    assert by_fn["weighted_sample"].kind == CLASS
    assert by_fn["weighted_sample"].options == ["Wood", "Metal"]
    general = by_fn["random_general.uniform"]
    assert (general.low, general.high) == (3.0, 4.0)


def test_sites_distinguish_call_paths_but_not_super(gen):
    _, log = _record(gen, 0)
    sites = [d.site for d in log.draws]
    assert len(sites) == len(set(sites))
    helper_sites = [s for s in sites if ">helper:" in s]
    assert len(helper_sites) == 2  # same helper, two call sites -> two params
    loop_sites = [s for s in sites if "#" in s]
    assert len(loop_sites) == 2  # 3 iterations: base site, #1, #2
    width = [s for s in sites if "__init__" in s]
    assert len(width) == 1 and width[0].count("__init__") == 1  # super() frame dropped


def test_draws_outside_module_pass_through(gen):
    with intercept(gen, "replay", {}):
        x = np.random.uniform(0, 1)  # caller is this test file: not intercepted
    assert 0 <= x <= 1


def test_missing_replay_value_raises(gen):
    _, log = _record(gen, 0)
    values = log.as_values()
    values.pop(next(iter(values)))
    with pytest.raises(KeyError, match="no value for draw"), intercept(gen, "replay", values):
        gen.sample()


def test_site_names_are_readable(gen):
    runs = []
    for seed in range(10):
        _, log = _record(gen, seed)
        runs.append(log.draws)
    files = {"": gen.__file__}
    names = autoschema.site_names(files, {d.site for r in runs for d in r})
    got = set(names.values())
    # dict entries are named by key, prefixed by the variable the dict is assigned to
    for expected in ("size", "count", "style", "local", "material", "general", "width/width"):
        assert f"out.{expected}" in got, (expected, sorted(got))
    for expected in ("branch", "out.loop", "out.loop_2", "out.loop_3"):
        assert expected in got, (expected, sorted(got))
    # helper draws are prefixed by the call site they come from
    assert any(n.startswith("out.first/helper") for n in got)
    assert any(n.startswith("out.second/helper") for n in got)
    assert any(n.startswith("cond_l") for n in got)  # if uniform() < 0.5
