"""Export assets built from schema params to simulator formats (URDF / MJCF / USD).

    from real2proc.procgen.export import export_asset

    path = export_asset("cabinet", params, out_dir="outputs/sim/cab0", fmt="urdf")

Runs the same steps as Infinigen's ``sim_factory.spawn_simready`` (kinematic compile,
apply modifiers, format exporter) on the object from ``build_asset``, with two changes:

- joint dynamics come from the params (adapter.joint_params), not a random draw;
- URDF inertials are recomputed (``real2proc.io.urdf_inertia``), working around the
  exporter's inertia bug.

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
from contextlib import contextmanager
from pathlib import Path

from real2proc.procgen.build import build_asset, get_adapter

FORMATS = ("urdf", "mjcf", "usd")
_EXTENSIONS = {"urdf": ".urdf", "mjcf": ".xml", "usd": ".usdc"}


@contextmanager
def _cleanup_new_datablocks():
    """Remove the objects, and then orphaned meshes / images, created inside the block.

    The exporters split the asset into per-part objects and bake textures, and leave
    all of it behind (some objects already unlinked from the scene).
    """
    import bpy

    objects, meshes, images = set(bpy.data.objects), set(bpy.data.meshes), set(bpy.data.images)
    try:
        yield
    finally:
        for o in [o for o in bpy.data.objects if o not in objects]:
            bpy.data.objects.remove(o, do_unlink=True)
        for m in [m for m in bpy.data.meshes if m not in meshes and m.users == 0]:
            bpy.data.meshes.remove(m)
        for i in [i for i in bpy.data.images if i not in images and i.users == 0]:
            bpy.data.images.remove(i)


def compile_and_export(
    obj, name: str, params: dict, fmt: str, out_dir: Path, seed: int, **kwargs
) -> Path:
    """Kinematic-compile ``obj`` and export it into ``out_dir``; returns the model file.

    Consumes ``obj`` (modifiers are applied).
    """
    from infinigen.core.sim import kinematic_compiler
    from infinigen.core.sim.exporters.factory import sim_exporter_factory
    from infinigen.core.util import blender as butil

    adapter = get_adapter(name)
    cls = adapter.factory_class
    blueprint = kinematic_compiler.compile(obj)
    butil.apply_modifiers(obj)
    blueprint["name"] = name

    joint_params = adapter.joint_params(params)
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
    with FixedSeed(seed), _cleanup_new_datablocks():
        obj = build_asset(name, params, seed=seed)
        path = compile_and_export(
            obj, name, params, fmt, out_dir, seed, visual_only=visual_only, image_res=image_res
        )
    if fmt == "urdf" and fix_inertia:
        from real2proc.io.urdf_inertia import fix_urdf_inertia

        fix_urdf_inertia(path)
    (out_dir / "params.json").write_text(
        json.dumps({"generator": name, "seed": seed, "params": params}, indent=2)
    )
    return path
