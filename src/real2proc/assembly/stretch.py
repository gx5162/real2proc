"""Stretch an exported URDF along its own x, y and z (stage E). No bpy.

    stretch_urdf("scene/assets/3/cabinet.urdf", "scene/sim/3", [1.2, 0.9, 1.0])

Stage D fits each asset to its object with a per-axis stretch. A stretched articulated
asset cannot be made by scaling the Blender object before export: Infinigen stores
joint positions, axes and limits as separate attributes that do not follow the mesh.
So the exported URDF is stretched instead. Infinigen's URDF exporter never rotates
link, joint or mesh frames (every ``rpy`` is 0), so a diagonal stretch S commutes with
every frame and is exact:

- mesh vertices x S (OBJ text rewritten, so materials, UVs and textures are kept;
  normals x S^-1, renormalised);
- every origin ``xyz`` x S (joints, visuals, collisions, inertials);
- joint axes -> S a / |S a|; prismatic limits x |S a| (a drawer slides further in a
  deeper cabinet);
- inertials, exactly for a body of the same density: mass x det S, centre of mass
  x S, second moments Sigma = tr(I)/2 - I -> det S * S Sigma S.

A URDF with a rotated frame is refused (ValueError).
"""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in (text or "0 0 0").split()])


def _fmt(v) -> str:
    return " ".join(repr(float(x)) for x in v)


def stretch_obj(src: Path, dst: Path, stretch: np.ndarray):
    """Rewrite an OBJ's ``v`` and ``vn`` lines; every other line is copied."""
    inv = 1.0 / stretch
    out = []
    for line in src.read_text().splitlines():
        if line.startswith("v "):
            parts = line.split()
            xyz = np.array([float(v) for v in parts[1:4]]) * stretch
            line = "v " + " ".join(f"{x:.8f}" for x in xyz) + "".join(" " + v for v in parts[4:])
        elif line.startswith("vn "):
            n = np.array([float(v) for v in line.split()[1:4]]) * inv
            n /= np.linalg.norm(n) + 1e-12
            line = "vn " + " ".join(f"{x:.6f}" for x in n)
        out.append(line)
    dst.write_text("\n".join(out) + "\n")


def stretch_inertia(inertia: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """Inertia tensor (about the centre of mass) of a body stretched by ``stretch``
    at the same density."""
    sigma = np.trace(inertia) / 2 * np.eye(3) - inertia  # second moments, sum m x x^T
    S = np.diag(stretch)
    sigma = np.prod(stretch) * S @ sigma @ S
    return np.trace(sigma) * np.eye(3) - sigma


_INERTIA_KEYS = (
    ("ixx", 0, 0),
    ("ixy", 0, 1),
    ("ixz", 0, 2),
    ("iyy", 1, 1),
    ("iyz", 1, 2),
    ("izz", 2, 2),
)


def stretch_urdf(urdf: str | Path, out_dir: str | Path, stretch) -> Path:
    """Copy the export directory of ``urdf`` to ``out_dir`` with the model stretched by
    ``stretch`` (3,) along the URDF root frame's axes; returns the new URDF path."""
    urdf, out_dir = Path(urdf), Path(out_dir)
    S = np.asarray(stretch, dtype=np.float64)
    if S.shape != (3,) or not (S > 0).all():
        raise ValueError(f"stretch must be 3 positive numbers, got {stretch}")
    tree = ET.parse(urdf)
    root = tree.getroot()
    for el in root.iter("origin"):
        if np.abs(_floats(el.get("rpy"))).max() > 1e-9:
            raise ValueError(f"{urdf}: rotated frame (rpy={el.get('rpy')}); cannot stretch")

    if out_dir.resolve() != urdf.parent.resolve():
        shutil.copytree(urdf.parent, out_dir, dirs_exist_ok=True)
    meshes = {el.get("filename") for el in root.iter("mesh")}
    for name in meshes:
        if not name.lower().endswith(".obj"):
            raise ValueError(f"{urdf}: only OBJ meshes can be stretched, got {name}")
        stretch_obj(urdf.parent / name, out_dir / name, S)

    for el in root.iter("origin"):
        if el.get("xyz") is not None:
            el.set("xyz", _fmt(_floats(el.get("xyz")) * S))
    for joint in root.findall("joint"):
        axis = joint.find("axis")
        if axis is None:
            continue
        a = _floats(axis.get("xyz"))
        a = a / (np.linalg.norm(a) + 1e-12)
        sa = a * S
        factor = float(np.linalg.norm(sa))
        axis.set("xyz", _fmt(sa / max(factor, 1e-12)))
        limit = joint.find("limit")
        if joint.get("type") == "prismatic" and limit is not None:
            for key in ("lower", "upper"):
                if limit.get(key) is not None:
                    limit.set(key, repr(float(limit.get(key)) * factor))
    for inertial in root.iter("inertial"):
        mass = inertial.find("mass")
        if mass is not None:
            mass.set("value", repr(float(mass.get("value")) * float(np.prod(S))))
        el = inertial.find("inertia")
        if el is not None:
            inertia = np.zeros((3, 3))
            for key, i, j in _INERTIA_KEYS:
                inertia[i, j] = inertia[j, i] = float(el.get(key, 0.0))
            inertia = stretch_inertia(inertia, S)
            for key, i, j in _INERTIA_KEYS:
                el.set(key, repr(float(inertia[i, j])))

    out = out_dir / urdf.name
    ET.indent(tree, space="  ")
    tree.write(out, encoding="unicode", xml_declaration=True)
    (out_dir / "stretch.json").write_text(json.dumps({"stretch": S.round(6).tolist()}) + "\n")
    return out
