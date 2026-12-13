"""Parameter encoding (inverse.encoding). Schema-only tests need no Blender; the build
tests need bpy + Infinigen (real2proc env)."""

import numpy as np
import pytest

from real2proc.inverse.encoding import ONEHOT_MAX, ParamEncoding
from real2proc.procgen.schema import SCHEMAS, Categorical, Continuous, Integer, Vector

NAMES = sorted(SCHEMAS)


def _random_params(schema, rng, p_absent=0.3) -> dict:
    """Random valid params straight from the schema bounds (not Infinigen's prior)."""
    out = {}
    for p in schema.params:
        if p.fixed or (p.conditional and rng.random() < p_absent):
            continue
        if isinstance(p, Continuous):
            out[p.name] = float(rng.uniform(p.low, p.high))
        elif isinstance(p, Integer):
            out[p.name] = int(rng.integers(p.low, p.high + 1))
        elif isinstance(p, Categorical):
            out[p.name] = p.choices[rng.integers(len(p.choices))]
        elif isinstance(p, Vector):
            n = p.size if p.size is not None else int(rng.integers(1, p.max_size + 1))
            if p.integer:
                out[p.name] = rng.integers(int(p.low), int(p.high) + 1, n).tolist()
            else:
                out[p.name] = rng.uniform(p.low, p.high, n).tolist()
    return out


@pytest.mark.parametrize("name", NAMES)
def test_layout_is_contiguous(name):
    enc = ParamEncoding(SCHEMAS[name])
    assert enc.slots[0].start == 0 and enc.slots[-1].stop == enc.dim
    for a, b in zip(enc.slots, enc.slots[1:]):
        assert a.stop == b.start and a.size > 0
    fixed = {p.name for p in SCHEMAS[name].params if p.fixed}
    assert not fixed & {s.name for s in enc.slots}
    assert len(enc.slots) == len(SCHEMAS[name].params) - len(fixed)


@pytest.mark.parametrize("name", NAMES)
def test_round_trip(name):
    s = SCHEMAS[name]
    enc = ParamEncoding(s)
    rng = np.random.default_rng(0)
    for _ in range(50):
        params = _random_params(s, rng)
        x, mask = enc.encode(params)
        assert x.dtype == np.float32 and np.all(np.abs(x) <= 1 + 1e-6)
        decoded = enc.decode(x)
        for slot in enc.slots:
            m = mask[slot.start : slot.stop]
            if slot.name not in params:
                assert not m.any(), slot.name  # absent conditional: no target
                continue
            p, v, d = s[slot.name], params[slot.name], decoded[slot.name]
            if isinstance(p, Continuous):
                assert d == pytest.approx(v, abs=1e-6 * (p.high - p.low) + 1e-9), slot.name
            elif isinstance(p, Vector):
                n = len(v)
                assert m[:n].all() and not m[n:].any(), slot.name
                np.testing.assert_allclose(d[:n], v, atol=1e-6 * (p.high - p.low) + 1e-9)
            else:
                assert d == v, slot.name


@pytest.mark.parametrize("name", NAMES)
def test_any_vector_decodes_to_valid_params(name):
    s = SCHEMAS[name]
    enc = ParamEncoding(s)
    rng = np.random.default_rng(1)
    for scale in (0.5, 3.0):  # inside and far outside [-1, 1]
        for _ in range(20):
            params = enc.decode(rng.normal(0, scale, enc.dim))
            s.validate(params)
            assert set(params) == {slot.name for slot in enc.slots}


def test_layout_kinds():
    enc = ParamEncoding(SCHEMAS["drawer"])
    kinds = {s.name: (s.kind, s.size) for s in enc.slots}
    assert kinds["size[0]"] == ("scalar", 1)
    assert kinds["num_rows"] == ("onehot", 3)  # randint(1, 4)
    assert kinds["body_material"] == ("onehot", len(SCHEMAS["drawer"]["body_material"].choices))
    assert "joint/drawer_slider.stiffness" not in kinds  # fixed
    big = [p for p in SCHEMAS["door"].params if isinstance(p, Integer) and not p.fixed]
    for p in big:
        slot = next(s for s in ParamEncoding(SCHEMAS["door"]).slots if s.name == p.name)
        assert slot.kind == ("onehot" if p.high - p.low + 1 <= ONEHOT_MAX else "scalar")


def test_encode_rejects_bad_params():
    s = SCHEMAS["drawer"]
    enc = ParamEncoding(s)
    params = _random_params(s, np.random.default_rng(0), p_absent=0)
    with pytest.raises(KeyError, match="missing"):
        enc.encode({k: v for k, v in params.items() if k != "thickness"})
    with pytest.raises(KeyError, match="unknown"):
        enc.encode({**params, "no_such_param": 1})
    with pytest.raises(ValueError, match="not among"):
        enc.encode({**params, "body_material": "Unobtainium"})


# ---------------------------------------------------------------- with Blender

BUILD_NAMES = ["cabinet", "door", "drawer", "lamp"]  # conditionals, vectors, both joints


@pytest.mark.parametrize("name", BUILD_NAMES)
def test_decoded_params_build_identical_geometry(name):
    """decode(encode(p)) adds values for conditional params the build never reached;
    the build ignores them and gives the same asset."""
    from real2proc.procgen.build import build_asset, mesh_fingerprint, sample_params
    from tests.test_procgen import _assert_same_geometry, _delete

    enc = ParamEncoding(SCHEMAS[name])
    for seed in (0, 1):
        params = sample_params(name, 200 + seed)
        decoded = enc.decode(enc.encode(params)[0])
        fps = []
        for p in (params, decoded):
            obj = build_asset(name, p, seed=seed)
            fps.append(mesh_fingerprint(obj))
            _delete(obj)
        _assert_same_geometry(*fps)


@pytest.mark.parametrize("name", NAMES)
def test_random_vectors_build(name):
    """What an untrained model produces still builds: replay fits values to each call
    (choice indices, class registries, vector lengths that depend on earlier draws)."""
    from real2proc.procgen.build import build_asset
    from tests.test_procgen import _delete

    enc = ParamEncoding(SCHEMAS[name])
    rng = np.random.default_rng(2)
    for _ in range(2):
        obj = build_asset(name, enc.decode(rng.normal(0, 1, enc.dim)), seed=0)
        _delete(obj)


def test_unpredicted_slots():
    """Joint dynamics cannot be seen in an image: enc.predicted is 0 on their slots."""
    enc = ParamEncoding(SCHEMAS["box"])
    joint = [s for s in enc.slots if s.name.startswith("joint/")]
    assert joint and len(joint) < len(enc.slots)
    for s in enc.slots:
        assert (enc.predicted[s.start : s.stop] == (0.0 if s in joint else 1.0)).all()
