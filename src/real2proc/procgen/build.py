"""Shortcuts for building Infinigen assets by generator name, and a geometry fingerprint.

    from real2proc.procgen.build import build_asset, sample_params

    params = sample_params("drawer", seed=0)       # or a model's prediction
    params["size[1]"] = 1.2
    obj = build_asset("drawer", params, seed=0)    # bpy object

Same as ``get_generator(name).sample(...)`` / ``.build(...)``; see ``procgen.generator``.
Geometry is a pure function of ``params``. ``seed`` only affects appearance randomness
inside material shaders. Joint dynamics (damping etc.) are export-time settings and are
not applied by ``build_asset``.
"""

from __future__ import annotations

import numpy as np

from real2proc.procgen.generator import get_generator


def sample_params(name: str, seed: int) -> dict:
    """Params from Infinigen's prior (one recorded native build, 0.2-3 s; needs bpy)."""
    return get_generator(name).sample(np.random.default_rng(seed))


def build_asset(name: str, params: dict, seed: int = 0):
    """Build one asset with exactly ``params``; returns the bpy object."""
    return get_generator(name).build(params, seed)


def face_vertices(obj) -> tuple[np.ndarray, int]:
    """(object-space coords [n, 3] of the evaluated mesh's vertices used by a face,
    number of faces).

    Skips vertices not used by any face (Infinigen sim assets carry isolated joint
    marker vertices, which would inflate a bounding box).
    """
    import bpy

    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        idx = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", idx)
        used = np.zeros(len(co), dtype=bool)
        used[idx] = True
        return co[used], len(me.polygons)
    finally:
        ev.to_mesh_clear()


def mesh_fingerprint(obj, decimals: int = 6) -> dict:
    """Summary of an object's evaluated face geometry, for equality checks."""
    co, n_faces = face_vertices(obj)
    if len(co) == 0:
        return {"n_verts": 0, "n_faces": n_faces}
    return {
        "n_verts": len(co),
        "n_faces": int(n_faces),
        "bbox_min": np.round(co.min(0), decimals).tolist(),
        "bbox_max": np.round(co.max(0), decimals).tolist(),
        "centroid": np.round(co.mean(0), decimals).tolist(),
        "second_moment": np.round((co**2).mean(0), decimals).tolist(),
    }
