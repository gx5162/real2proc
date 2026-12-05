"""Export assets built from schema params to simulator formats (URDF / MJCF / USD).

    from real2proc.procgen.export import export_asset

    path = export_asset("cabinet", params, out_dir="outputs/sim/cab0", fmt="urdf")

Runs the same steps as Infinigen's ``sim_factory.spawn_simready`` (kinematic compile,
apply modifiers, format exporter) on the object from ``build_asset``, with two changes:

- joint dynamics come from the params (Generator.joint_params), not a random draw;
- URDF inertials are recomputed (``real2proc.io.urdf_inertia``), working around the
  exporter's inertia bug.

Static generators (no joints: beds, tables, shelves...) bypass the kinematic compiler:
``export_static`` writes one link fixed to the world, with the same baked visual mesh
and convex collision pieces (URDF / MJCF; no USD).

Collision meshes are exported by default (``visual_only=False``); Infinigen's exporters
default to visual-only, which gives a model nothing to collide with.

Randomness left to ``seed``: material shaders, and per-mesh material physics (density,
friction), which Infinigen samples from the global numpy RNG at export time. Both are
fixed by running the whole build + export under ``FixedSeed(seed)``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from real2proc.procgen.bpy_cleanup import cleanup_new_datablocks
from real2proc.procgen.build import build_asset
from real2proc.procgen.generator import get_generator

FORMATS = ("urdf", "mjcf", "usd")
_EXTENSIONS = {"urdf": ".urdf", "mjcf": ".xml", "usd": ".usdc"}


def compile_and_export(
    obj, name: str, params: dict, fmt: str, out_dir: Path, seed: int, **kwargs
) -> Path:
    """Kinematic-compile ``obj`` and export it into ``out_dir``; returns the model file.

    Consumes ``obj`` (modifiers are applied).
    """
    from infinigen.core.sim import kinematic_compiler
    from infinigen.core.sim.exporters.factory import sim_exporter_factory
    from infinigen.core.util import blender as butil

    gen = get_generator(name)
    cls = gen.factory_class
    blueprint = kinematic_compiler.compile(obj)
    butil.apply_modifiers(obj)
    blueprint["name"] = name

    joint_params = gen.joint_params(params)
    export = sim_exporter_factory(exporter=fmt, legacy=False)
    with tempfile.TemporaryDirectory(prefix="real2proc_export_") as tmp:
        model_path, _ = export(
            blend_obj=obj,
            sim_blueprint=blueprint,
            seed=seed,
            sample_joint_params_fn=lambda: joint_params,
            export_dir=Path(tmp),
            options=cls.__dict__.get("options"),
            extra_exclude=cls.__dict__.get("extra_exclude"),
            **kwargs,
        )
        # Infinigen writes <tmp>/<name>/<seed>/...; flatten into out_dir.
        produced = Path(model_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in produced.iterdir():
            dest = out_dir / item.name
            if dest.is_dir():
                shutil.rmtree(dest)
            elif dest.exists():
                dest.unlink()
            shutil.move(str(item), dest)
    return out_dir / Path(model_path).name


STATIC_FORMATS = ("urdf", "mjcf")


def _join_asset(obj):
    """The asset and its children as one mesh object, modifiers applied, in world
    coordinates (a static asset is one rigid body). Consumes ``obj``."""
    import bpy
    from infinigen.core.util import blender as butil

    parts = [obj, *obj.children_recursive]
    for o in parts:
        butil.apply_modifiers(o)
    for o in parts:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in parts:
        butil.apply_transform(o, loc=True)
    parts = [o for o in parts if o.type == "MESH" and len(o.data.vertices)]
    if not parts:
        raise ValueError("static asset has no mesh")
    joined = butil.join_objects(parts) if len(parts) > 1 else parts[0]
    bpy.context.view_layer.update()
    return joined


def export_static(obj, name: str, fmt: str, out_dir: Path, visual_only: bool, image_res: int):
    """One rigid link fixed to the world (like the sim exports' base), with Infinigen's
    baked-texture visual mesh and convex-decomposed collision meshes; returns the model
    file. Consumes ``obj``."""
    import numpy as np
    from infinigen.core.sim.exporters import utils as exputils
    from infinigen.tools.export import export_sim_ready

    if fmt not in STATIC_FORMATS:
        raise ValueError(f"{name}: static assets export to {STATIC_FORMATS}, not {fmt!r}")
    mesh = _join_asset(obj)
    center = np.asarray(exputils.get_aabb_center(mesh), dtype=float)
    mass = _static_mass(mesh)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = out_dir / "assets"
    if assets.exists():
        shutil.rmtree(assets)
    paths = export_sim_ready(
        mesh, output_folder=assets, image_res=image_res, translation=tuple(-center),
        separate_asset_dirs=False, name=name, visual_only=visual_only,
    )  # fmt: skip
    rel = lambda p: Path(p).relative_to(out_dir).as_posix()
    visual, collisions = rel(paths["visual"][0]), [rel(p) for p in paths["collision"]]
    xyz = " ".join(repr(float(v)) for v in center)
    if fmt == "urdf":
        path = _write_static_urdf(out_dir / f"{name}.urdf", visual, collisions, xyz, mass)
    else:
        path = _write_static_mjcf(out_dir / f"{name}.xml", name, visual, collisions, xyz)
    lo, hi = mesh.bound_box[0], mesh.bound_box[6]
    meta = {"static": True, "mass": mass, "bbox_min": list(lo), "bbox_max": list(hi)}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return path


def _static_mass(mesh) -> float:
    """As Infinigen's URDF exporter: density of the first face's material (sampled from
    its physics ranges) x mesh volume."""
    import bmesh
    from infinigen.core.sim.physics import material_physics

    density = material_physics.get_material_properties(mesh)["density"]
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    volume = bm.calc_volume(signed=False)
    bm.free()
    return float(density * volume)


def _write_static_urdf(
    path: Path, visual: str, collisions: list[str], xyz: str, mass: float
) -> Path:
    import xml.etree.ElementTree as ET

    robot = ET.Element("robot", name="object")
    ET.SubElement(robot, "link", name="world")
    joint = ET.SubElement(robot, "joint", name="world_joint", type="fixed")
    ET.SubElement(joint, "origin", xyz="0.0 0.0 0.0")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="link_0")
    link = ET.SubElement(robot, "link", name="link_0")
    vis = ET.SubElement(link, "visual")
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=visual)
    ET.SubElement(vis, "origin", xyz=xyz)
    # mass as Infinigen's; centre of mass and inertia are placeholders that
    # urdf_inertia.fix_urdf_inertia recomputes from the visual mesh
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=xyz, rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=repr(mass))
    ET.SubElement(inertial, "inertia", ixx="1", ixy="0", ixz="0", iyy="1", iyz="0", izz="1")
    for c in collisions:
        col = ET.SubElement(link, "collision")
        ET.SubElement(ET.SubElement(col, "geometry"), "mesh", filename=c)
        ET.SubElement(col, "origin", xyz=xyz)
    tree = ET.ElementTree(robot)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="unicode", xml_declaration=True)
    return path


def _write_static_mjcf(path: Path, name: str, visual: str, collisions: list[str], xyz: str) -> Path:
    """MJCF: a static body (no freejoint) with a visual-only mesh geom (with its baked
    texture) and collision-only convex pieces."""
    import xml.etree.ElementTree as ET

    texture = None
    mtl = (path.parent / visual).with_suffix(".mtl")
    if mtl.exists():
        for line in mtl.read_text().splitlines():
            if line.strip().startswith("map_Kd"):
                texture = (Path(visual).parent / line.split(maxsplit=1)[1].strip()).as_posix()
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "mesh", name="visual", file=visual)
    if texture:
        ET.SubElement(asset, "texture", name="tex", type="2d", file=texture)
        ET.SubElement(asset, "material", name="mat", texture="tex")
    for k, c in enumerate(collisions):
        ET.SubElement(asset, "mesh", name=f"col{k}", file=c)
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="link_0", pos=xyz)
    vis = {"type": "mesh", "mesh": "visual", "contype": "0", "conaffinity": "0", "group": "2"}
    if texture:
        vis["material"] = "mat"
    ET.SubElement(body, "geom", name="visual", **vis)
    for k in range(len(collisions)):
        ET.SubElement(body, "geom", name=f"col{k}", type="mesh", mesh=f"col{k}", group="3")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="unicode")
    return path


def export_asset(
    name: str,
    params: dict,
    out_dir: str | Path,
    fmt: str = "urdf",
    seed: int = 0,
    visual_only: bool = False,
    image_res: int = 512,
    fix_inertia: bool = True,
) -> Path:
    """Build ``params`` and export to ``fmt`` in ``out_dir``; returns the model file path.

    ``out_dir`` receives the model file, ``assets/``, Infinigen's ``metadata.json`` and
    our ``params.json`` (params + seed, enough to rebuild the export exactly).
    """
    from infinigen.core.util.math import FixedSeed

    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    out_dir = Path(out_dir)
    with FixedSeed(seed), cleanup_new_datablocks():
        obj = build_asset(name, params, seed=seed)
        if get_generator(name).static:
            path = export_static(obj, name, fmt, out_dir, visual_only, image_res)
        else:
            path = compile_and_export(
                obj, name, params, fmt, out_dir, seed, visual_only=visual_only,
                image_res=image_res,
            )  # fmt: skip
    if fmt == "urdf" and fix_inertia:
        from real2proc.io.urdf_inertia import fix_urdf_inertia

        fix_urdf_inertia(path)
    (out_dir / "params.json").write_text(
        json.dumps({"generator": name, "seed": seed, "params": params}, indent=2)
    )
    return path
