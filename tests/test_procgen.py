"""Tests for procgen schemas and build_asset. Require bpy + Infinigen (real2proc env)."""

import numpy as np
import pytest

from real2proc.procgen.build import build_asset, mesh_fingerprint, sample_params
from real2proc.procgen.generator import GENERATORS
from real2proc.procgen.schema import SCHEMAS, Categorical

NAMES = sorted(GENERATORS)
# Sampling runs a native build, so few seeds per generator. Schemas were generated from
# seeds 0..99; tests use other seeds, so a branch schema generation never saw shows up
# as an UnknownDrawError.
N_SAMPLE = 2
NATIVE_SEEDS = range(5001, 5006)


def _delete(obj):
    from infinigen.core.util import blender as butil

    butil.delete(obj)


def _assert_same_geometry(a: dict, b: dict):
    assert a["n_verts"] == b["n_verts"] and a["n_faces"] == b["n_faces"], (a, b)
    for k in ("bbox_min", "bbox_max", "centroid", "second_moment"):
        np.testing.assert_allclose(a[k], b[k], atol=1e-5, err_msg=k)


# ---------------------------------------------------------------- schema checks


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_well_formed(name):
    s = SCHEMAS[name]
    names = [p.name for p in s.params]
    assert len(names) == len(set(names))
    for p in s.params:
        if hasattr(p, "low"):
            assert p.low < p.high or (p.fixed and p.low == p.high), p.name
        if isinstance(p, Categorical):
            assert len(p.choices) == len(p.weights) and min(p.weights) >= 0 < sum(p.weights)
            assert not p.labels or len(p.labels) == len(p.choices)


@pytest.mark.parametrize(
    "param, registry", [("body_material", "shelf_board"), ("handle_material", "hard_materials")]
)
def test_material_weights_match_infinigen(param, registry):
    """Class-registry choices record Infinigen's registry weights."""
    from infinigen.assets.composition import material_assignments

    p = SCHEMAS["drawer"][param]
    ref = {cls.__name__: float(w) for cls, w in getattr(material_assignments, registry)}
    total = sum(ref.values())
    assert dict(zip(p.choices, p.probs)) == pytest.approx({k: w / total for k, w in ref.items()})


@pytest.mark.parametrize("name", NAMES)
def test_sampling_is_deterministic(name):
    assert sample_params(name, 7) == sample_params(name, 7)


@pytest.mark.parametrize("name", NAMES)
def test_sampled_params_validate(name):
    for seed in range(N_SAMPLE):
        SCHEMAS[name].validate(sample_params(name, 10_000 + seed))


def test_validate_rejects_bad_params():
    s, p = SCHEMAS["drawer"], sample_params("drawer", 0)
    with pytest.raises(ValueError, match="outside"):
        s.validate({**p, "size[1]": 2.0})
    with pytest.raises(ValueError, match="missing"):
        s.validate({k: v for k, v in p.items() if k != "thickness"})
    with pytest.raises(ValueError, match="not an integer"):
        s.validate({**p, "num_rows": 1.5})
    with pytest.raises(ValueError, match="unknown"):
        s.validate({**p, "no_such_param": 0})
    s.validate({k: v for k, v in p.items() if not s[k].fixed})  # fixed params may be absent


# ---------------------------------------------------------------- build checks


@pytest.mark.parametrize("name", NAMES)
def test_build_is_seed_independent(name):
    """Same params under different seeds -> identical geometry."""
    params = sample_params(name, 100)
    fps = []
    for seed in (1, 2):
        obj = build_asset(name, params, seed=seed)
        fps.append(mesh_fingerprint(obj))
        _delete(obj)
    _assert_same_geometry(*fps)


@pytest.mark.parametrize("name", NAMES)
def test_build_matches_native(name):
    """Infinigen's own sample, read back into schema params and rebuilt, matches."""
    gen = GENERATORS[name]
    for seed in NATIVE_SEEDS:
        native_obj, params = gen.native_build(seed)
        native_fp = mesh_fingerprint(native_obj)
        _delete(native_obj)
        gen.schema.validate(params)
        obj = build_asset(name, params, seed=seed + 1)
        _assert_same_geometry(native_fp, mesh_fingerprint(obj))
        _delete(obj)


def _material_values(before) -> np.ndarray:
    """Node input values of the materials created since ``before`` (a set of materials)."""
    import bpy

    vals = []
    for m in sorted((m for m in bpy.data.materials if m not in before), key=lambda m: m.name):
        for n in sorted(m.node_tree.nodes if m.node_tree else [], key=lambda n: n.name):
            for i in n.inputs:
                v = getattr(i, "default_value", None)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
                elif v is not None and not isinstance(v, str):
                    try:
                        vals += [float(x) for x in v]
                    except TypeError:
                        pass  # object / image references
    return np.array(vals)


@pytest.mark.parametrize("name", ["box", "cabinet", "door", "bed", "chair", "dining_table"])
def test_params_and_seed_reproduce_materials(name):
    """build(params, seed) gives the native build's materials: replayed draws still
    advance the RNG, so material shaders drawing after them see the same stream."""
    import bpy

    gen = GENERATORS[name]
    seed = NATIVE_SEEDS[0]
    before = set(bpy.data.materials)
    native_obj, params = gen.native_build(seed)
    native = _material_values(before)
    _delete(native_obj)
    before = set(bpy.data.materials)
    obj = build_asset(name, params, seed=seed)
    rebuilt = _material_values(before)
    _delete(obj)
    assert native.size > 0
    assert native.shape == rebuilt.shape
    np.testing.assert_allclose(native, rebuilt)


def test_params_change_geometry():
    """Sanity: the builder is actually driven by params."""
    p = sample_params("drawer", 0)
    a = build_asset("drawer", {**p, "size[1]": 0.8})
    fa = mesh_fingerprint(a)
    _delete(a)
    b = build_asset("drawer", {**p, "size[1]": 1.4})
    fb = mesh_fingerprint(b)
    _delete(b)
    assert fb["bbox_max"][1] - fb["bbox_min"][1] == pytest.approx(1.4, abs=1e-4)
    assert fa["bbox_max"][1] - fa["bbox_min"][1] == pytest.approx(0.8, abs=1e-4)
