"""Tests for procgen schemas and build_asset. Require bpy + Infinigen (real2proc env)."""

import numpy as np
import pytest

from real2proc.procgen.build import ADAPTERS, build_asset, mesh_fingerprint, sample_params
from real2proc.procgen.schema import SCHEMAS, Categorical

GENERATORS = sorted(ADAPTERS)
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
        if p.active_if:
            assert p.active_if[0] in names, p.name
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


@pytest.mark.parametrize("name", GENERATORS)
def test_sampling_is_deterministic(name):
    assert sample_params(name, 7) == sample_params(name, 7)


@pytest.mark.parametrize("name", GENERATORS)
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


@pytest.mark.parametrize("name", GENERATORS)
def test_build_is_seed_independent(name):
    """Same params under different seeds -> identical geometry."""
    params = sample_params(name, 100)
    fps = []
    for seed in (1, 2):
        obj = build_asset(name, params, seed=seed)
        fps.append(mesh_fingerprint(obj))
        _delete(obj)
    _assert_same_geometry(*fps)


@pytest.mark.parametrize("name", GENERATORS)
def test_build_matches_native(name):
    """Infinigen's own sample, read back into schema params and rebuilt, matches."""
    adapter = ADAPTERS[name]
    for seed in NATIVE_SEEDS:
        native_obj, params = adapter.native_build(seed)
        native_fp = mesh_fingerprint(native_obj)
        _delete(native_obj)
        adapter.schema.validate(params)
        obj = build_asset(name, params, seed=seed + 1)
        _assert_same_geometry(native_fp, mesh_fingerprint(obj))
        _delete(obj)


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
