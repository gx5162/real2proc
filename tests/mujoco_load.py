"""Test helper: load exported URDF / MJCF models into MuJoCo (no bpy)."""

from __future__ import annotations

import re
from pathlib import Path

# MuJoCo's URDF importer strips mesh paths to basenames by default; point it at assets/.
_URDF_COMPILER = (
    '<mujoco><compiler meshdir="assets/" strippath="true" discardvisual="false" '
    'fusestatic="false"/></mujoco>'
)


def load_model(path: str | Path):
    """Return an ``mujoco.MjModel`` for an Infinigen-exported .urdf or MJCF .xml."""
    import mujoco

    path = Path(path)
    if path.suffix != ".urdf":
        return mujoco.MjModel.from_xml_path(str(path))
    xml = re.sub(r"<\?xml[^>]*\?>", "", path.read_text())
    xml, n = re.subn(r"(<robot\b[^>]*>)", r"\1" + _URDF_COMPILER, xml, count=1)
    if n != 1:
        raise ValueError(f"no <robot> element in {path}")
    # write next to the original so relative mesh paths resolve
    tmp = path.with_name(f".{path.stem}.mujoco.urdf")
    tmp.write_text(xml)
    try:
        return mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()


def joints(model) -> list[dict]:
    """Joint summary: name, type ('hinge'/'slide'/...), axis, range, damping, friction."""
    import mujoco

    kinds = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
    out = []
    for j in range(model.njnt):
        dof = model.jnt_dofadr[j]
        out.append(
            {
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j),
                "type": kinds[int(model.jnt_type[j])],
                "body": int(model.jnt_bodyid[j]),
                "axis": model.jnt_axis[j].copy(),
                "range": model.jnt_range[j].copy(),
                "limited": bool(model.jnt_limited[j]),
                "damping": float(model.dof_damping[dof]),
                "frictionloss": float(model.dof_frictionloss[dof]),
            }
        )
    return out
