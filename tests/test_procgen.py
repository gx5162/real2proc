"""Tests for procgen schemas and build_asset. Require bpy + Infinigen (real2proc env)."""

import numpy as np
import pytest

from real2proc.procgen.build import ADAPTERS, build_asset, mesh_fingerprint, sample_params
from real2proc.procgen.schema import Categorical, ContinuousList, Integer
from real2proc.procgen.schemas import SCHEMAS

GENERATORS = sorted(ADAPTERS)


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
        if isinstance(p, ContinuousList):
            assert isinstance(s[p.length_param], Integer)
        if hasattr(p, "low"):
            assert p.low < p.high, p.name
        if isinstance(p, Categorical):
            assert len(p.choices) == len(p.weights) and min(p.weights) > 0


def test_drawer_material_weights_match_infinigen():
    from real2proc.procgen.adapters.base import registry_weights

    s = SCHEMAS["drawer"]
    for param, registry in [
        ("body_material", "shelf_board"),
        ("handle_material", "hard_materials"),
    ]:
        ours = dict(zip(s[param].choices, s[param].probs))
        ref = registry_weights(registry)
        total = sum(ref.values())
        assert set(ours) == set(ref)
        for k, w in ref.items():
            assert ours[k] == pytest.approx(w / total), k


@pytest.mark.parametrize("name", GENERATORS)
def test_sampled_params_validate(name):
    for seed in range(50):
        SCHEMAS[name].validate(sample_params(name, seed))


def test_validate_rejects_bad_params():
    p = sample_params("cabinet", 0)
    with pytest.raises(ValueError, match="outside"):
        SCHEMAS["cabinet"].validate({**p, "shelf_depth": 2.0})
    with pytest.raises(ValueError, match="missing"):
        SCHEMAS["cabinet"].validate({k: v for k, v in p.items() if k != "cell_width"})
    with pytest.raises(ValueError, match="length"):
        SCHEMAS["cabinet"].validate({**p, "cell_heights": p["cell_heights"][:-1]})


# ---------------------------------------------------------------- build checks


@pytest.mark.parametrize("name", GENERATORS)
def test_build_is_seed_independent(name):
    """Same params under different seeds -> identical geometry."""
    for k in range(3):
        params = sample_params(name, 100 + k)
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
    for seed in range(1001, 1021):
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
    a = build_asset("drawer", {**p, "width": 0.8})
    fa = mesh_fingerprint(a)
    _delete(a)
    b = build_asset("drawer", {**p, "width": 1.4})
    fb = mesh_fingerprint(b)
    _delete(b)
    assert fb["bbox_max"][1] - fb["bbox_min"][1] == pytest.approx(1.4, abs=1e-4)
    assert fa["bbox_max"][1] - fa["bbox_min"][1] == pytest.approx(0.8, abs=1e-4)
