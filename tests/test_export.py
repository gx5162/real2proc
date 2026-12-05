"""Export of params-built assets to URDF / MJCF. Requires bpy + Infinigen + mujoco."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from real2proc.io.mujoco_load import joints, load_model
from real2proc.io.urdf_inertia import read_inertials
from real2proc.procgen.build import sample_params
from real2proc.procgen.export import export_asset
from real2proc.procgen.generator import GENERATORS
from real2proc.procgen.schema import SCHEMAS

# full (collision) exports + simulation for two generators (hinge and slider joints);
# every generator gets the kinematic comparison against Infinigen's own export
SIM_NAMES = ["cabinet", "drawer"]
ALL_NAMES = sorted(n for n, g in GENERATORS.items() if not g.static)  # articulated
STATIC_NAMES = ["bed", "dining_table"]  # one link, no joints (procgen.export.export_static)
PARAM_SEEDS = (3, 7)


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """{(name, param_seed, fmt): model path}, full (collision) exports."""
    root = tmp_path_factory.mktemp("exports")
    out = {}
    for name in SIM_NAMES:
        for s in PARAM_SEEDS:
            params = sample_params(name, s)
            for fmt in ("urdf", "mjcf"):
                out[name, s, fmt] = export_asset(
                    name, params, root / f"{name}_{s}_{fmt}", fmt, seed=s
                )
    return out


def _cabinet_doors(params):
    """Infinigen (shelves/cabinet.py): one door if the carcass is narrower than 0.55 m."""
    choice = SCHEMAS["cabinet"]["shelf_params/shelf_cell_width[0]"]
    base = float(choice.labels[choice.choices.index(params["shelf_params/shelf_cell_width[0]"])])
    cell = base * np.clip(params["shelf_params/shelf_cell_width[0]_2"], 0.75, 1.25)
    side = np.clip(params["shelf/side_board_thickness"], 0.015, 0.025)
    return 1 if cell + 2 * side < 0.55 else 2


def _expected_joints(name, params):
    if name == "cabinet":
        return "hinge", _cabinet_doors(params)
    return "slide", params["num_rows"] * params["num_columns"]


@pytest.mark.parametrize("fmt", ["urdf", "mjcf"])
@pytest.mark.parametrize("name", SIM_NAMES)
def test_joint_structure_matches_params(exports, name, fmt):
    for s in PARAM_SEEDS:
        params = sample_params(name, s)
        js = joints(load_model(exports[name, s, fmt]))
        kind, count = _expected_joints(name, params)
        assert [j["type"] for j in js] == [kind] * count, (s, js)
        for j in js:
            assert j["limited"]
            if name == "cabinet":
                np.testing.assert_allclose(np.abs(j["axis"]), [0, 0, 1], atol=1e-6)
                np.testing.assert_allclose(j["range"], [0.0, 2.3], atol=1e-5)

            else:
                np.testing.assert_allclose(j["axis"], [1, 0, 0], atol=1e-6)
                lo, hi = j["range"]
                assert lo == 0.0 and 0.05 < hi < params["size[0]"]
                assert j["damping"] == pytest.approx(params["joint/drawer_slider.damping"])
        if name == "cabinet":
            # right door: "cabinet_hinge", left door (2-door cabinets): "cabinet_hinge_multiple"
            labels = ["cabinet_hinge", "cabinet_hinge_multiple"][:count]
            expected = sorted(params[f"joint/{k}.damping"] for k in labels)
            np.testing.assert_allclose(sorted(j["damping"] for j in js), expected, rtol=1e-6)
        if name == "cabinet" and count == 2:  # doors hinge on opposite sides
            assert js[0]["axis"][2] * js[1]["axis"][2] < 0


@pytest.mark.parametrize("name", SIM_NAMES)
def test_urdf_has_one_valid_inertial_per_link(exports, name):
    for s in PARAM_SEEDS:
        for link, p in read_inertials(exports[name, s, "urdf"]).items():
            assert p.mass > 0, link
            eig = np.linalg.eigvalsh(p.inertia)
            assert eig.min() > 0, (link, eig)
            # triangle inequality of principal moments (physically realisable body)
            assert eig[0] + eig[1] >= eig[2] * (1 - 1e-6), (link, eig)


@pytest.mark.parametrize("name", SIM_NAMES)
def test_urdf_inertia_agrees_with_mujoco(exports, name):
    """Our URDF inertials vs MuJoCo's own mesh integration on the MJCF export.

    The MJCF computes inertia from the convex collision hulls, which overfill slightly,
    so compare mass-normalised principal moments of the moving links.
    """
    for s in PARAM_SEEDS:
        urdf = load_model(exports[name, s, "urdf"])
        mjcf = load_model(exports[name, s, "mjcf"])
        for ju, jm in zip(joints(urdf), joints(mjcf)):
            bu, bm = ju["body"], jm["body"]
            iu = np.sort(urdf.body_inertia[bu]) / urdf.body_mass[bu]
            im = np.sort(mjcf.body_inertia[bm]) / mjcf.body_mass[bm]
            np.testing.assert_allclose(iu, im, rtol=0.05, err_msg=f"{name} {s} {ju['name']}")
            assert urdf.body_mass[bu] == pytest.approx(mjcf.body_mass[bm], rel=0.25)


@pytest.mark.parametrize("name", SIM_NAMES)
def test_joints_open_in_simulation(exports, name):
    """Driving each joint past its friction opens it, without jamming on the collision
    hulls or leaving its limits."""
    for s in PARAM_SEEDS:
        model = load_model(exports[name, s, "mjcf"])
        data = mujoco.MjData(model)
        js = joints(model)
        for k, j in enumerate(js):
            # enough to beat Infinigen's frictionloss (1000) and damping
            data.qfrc_applied[model.jnt_dofadr[k]] = 2.0 * (j["frictionloss"] + 100)
        for _ in range(int(2.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all()
        for k, j in enumerate(js):
            q = data.qpos[model.jnt_qposadr[k]]
            lo, hi = j["range"]
            assert q > lo + 0.5 * (hi - lo), (name, s, j["name"], q, j["range"])
            # MuJoCo limits are soft: a joint pushed into its limit sinks in slightly
            assert q < hi + 0.05 * (hi - lo), (name, s, j["name"], q, j["range"])


@pytest.mark.parametrize("name", ALL_NAMES)
def test_matches_native_spawn_simready(tmp_path, name):
    """Our export of Infinigen's own sample has the same kinematic tree as
    Infinigen's spawn_simready export (dynamics/materials aside)."""
    from infinigen.core.sim.sim_factory import spawn_simready

    gen = GENERATORS[name]
    for seed in (5001,):
        native_path, _ = spawn_simready(
            name, exporter="mjcf", export_dir=tmp_path / "native", seed=seed, visual_only=True
        )
        native_obj, params = gen.native_build(seed)
        from infinigen.core.util import blender as butil

        butil.delete(native_obj)
        ours_path = export_asset(
            name, params, tmp_path / f"ours_{seed}", "mjcf", seed=seed, visual_only=True
        )
        a, b = load_model(native_path), load_model(ours_path)
        assert a.nbody == b.nbody and a.njnt == b.njnt
        np.testing.assert_allclose(a.body_pos, b.body_pos, atol=1e-5)
        np.testing.assert_allclose(a.jnt_pos, b.jnt_pos, atol=1e-5)
        np.testing.assert_allclose(a.jnt_axis, b.jnt_axis, atol=1e-6)
        np.testing.assert_allclose(a.jnt_range, b.jnt_range, atol=1e-6)
        np.testing.assert_array_equal(a.jnt_type, b.jnt_type)


def test_export_is_reproducible(tmp_path):
    params = sample_params("drawer", 5)
    paths = [export_asset("drawer", params, tmp_path / f"run{k}", "urdf", seed=5) for k in range(2)]
    texts = [Path(p).read_text() for p in paths]
    assert texts[0] == texts[1]


# ---------------------------------------------------------------- static assets


@pytest.fixture(scope="module")
def static_exports(tmp_path_factory):
    """{(name, fmt): (model path, built asset's bounds)}."""
    from real2proc.procgen.build import build_asset, face_vertices
    from tests.test_procgen import _delete

    root = tmp_path_factory.mktemp("static")
    out = {}
    for name in STATIC_NAMES:
        params = sample_params(name, 3)
        obj = build_asset(name, params, seed=3)
        co = np.concatenate([_world_verts(o) for o in [obj, *obj.children_recursive]
                             if o.type == "MESH"])  # fmt: skip
        _delete(obj)
        bounds = np.stack([co.min(0), co.max(0)])
        for fmt in ("urdf", "mjcf"):
            out[name, fmt] = export_asset(name, params, root / f"{name}_{fmt}", fmt, seed=3), bounds
    return out


def _world_verts(obj):
    from real2proc.procgen.build import face_vertices

    co, _ = face_vertices(obj)
    mw = np.array(obj.matrix_world)
    return co @ mw[:3, :3].T + mw[:3, 3]


@pytest.mark.parametrize("name", STATIC_NAMES)
def test_static_export_is_one_rigid_link(static_exports, name):
    from real2proc.placement.icp import load_urdf_mesh

    urdf, bounds = static_exports[name, "urdf"]
    np.testing.assert_allclose(load_urdf_mesh(urdf).bounds, bounds, atol=2e-3)
    (link, props), = read_inertials(urdf).items()
    assert link == "link_0" and props.mass > 0
    assert np.all(np.linalg.eigvalsh(props.inertia) > 0)
    for fmt in ("urdf", "mjcf"):
        model = load_model(static_exports[name, fmt][0])
        assert model.njnt == 0 and not joints(model)
        assert model.ngeom > 1  # collision pieces


@pytest.mark.parametrize("name", STATIC_NAMES)
def test_static_asset_supports_a_dropped_object(static_exports, name):
    """A ball dropped over the asset's centre comes to rest on it, not through it."""
    path, (lo, hi) = static_exports[name, "mjcf"]
    c = (lo + hi) / 2
    xml = Path(path).read_text().replace(
        "</worldbody>",
        f'<body pos="{c[0]} {c[1]} {hi[2] + 0.3}"><freejoint/>'
        '<geom type="sphere" size="0.05" mass="1"/></body></worldbody>',
    )
    drop = Path(path).with_name("drop.xml")
    drop.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(drop))
    data = mujoco.MjData(model)
    for _ in range(2000):
        mujoco.mj_step(model, data)
    assert lo[2] + 0.1 < data.qpos[2] < hi[2] + 0.3  # held above the asset's bottom
    assert abs(data.qvel[2]) < 1e-2  # resting vertically (may roll on a curved top)


def test_static_export_is_reproducible_and_refuses_usd(tmp_path):
    params = sample_params("desk", 5)
    paths = [export_asset("desk", params, tmp_path / f"run{k}", "urdf", seed=5) for k in range(2)]
    assert Path(paths[0]).read_text() == Path(paths[1]).read_text()
    with pytest.raises(ValueError, match="static"):
        export_asset("desk", params, tmp_path / "usd", "usd", seed=5)
