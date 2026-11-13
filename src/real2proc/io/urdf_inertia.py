"""Recompute link inertials in URDFs written by Infinigen's URDF exporter.

Infinigen 1.26.0 ``urdf_exporter.URDFBuilder._populate_links`` writes, per visual mesh:

- a correct mass (material density x world-space volume), but
- an inertia tensor computed by trimesh at density 1 (``mass_properties["density"] =
  mass / t.volume`` is a no-op because ``mass`` is an XML element), with negative
  products of inertia clipped to zero, and
- an ``<inertial><origin>`` in the object's world frame rather than the link frame,
- one ``<inertial>`` per visual mesh, although URDF allows at most one per link.

``fix_urdf_inertia`` keeps the exporter's per-mesh masses and replaces every link's
inertials by one: the combined centre of mass and the full inertia tensor about it, in
the link frame, computed from the exported mesh files. No bpy dependency.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Below this volume (m^3) a mesh is treated as a solid box of its bounding box.
_MIN_VOLUME = 1e-9


@dataclass
class MassProps:
    mass: float
    com: np.ndarray  # (3,), link frame
    inertia: np.ndarray  # (3, 3), about com, link-frame axes

    def to_dict(self) -> dict:
        return {"mass": self.mass, "com": self.com.tolist(), "inertia": self.inertia.tolist()}


def _floats(text: str | None, n: int = 3) -> np.ndarray:
    if not text:
        return np.zeros(n)
    return np.array([float(x) for x in text.split()], dtype=float)


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_closed_mesh(path: Path):
    """Load a mesh file and weld vertices by position.

    Infinigen's OBJ export splits vertices along UV / normal seams, so the raw mesh is
    never watertight; welding by position restores the closed surface.
    """
    import trimesh

    raw = trimesh.load(path, force="mesh", process=False)
    mesh = trimesh.Trimesh(vertices=raw.vertices, faces=raw.faces, process=True)
    mesh.merge_vertices(digits_vertex=6)
    return mesh


def mesh_mass_props(mesh, mass: float) -> MassProps:
    """Mass properties of ``mesh`` scaled to total ``mass``, in the mesh's own frame.

    Uses the closed-surface integrals when the mesh is watertight with positive volume,
    else falls back to a solid box filling the mesh's bounding box.
    """
    if mesh.is_watertight and mesh.volume > _MIN_VOLUME:
        if mesh.volume < 0:  # inward-facing normals
            mesh.invert()
        scale = mass / mesh.volume  # trimesh integrals use density 1
        return MassProps(
            mass, np.asarray(mesh.center_mass), np.asarray(mesh.moment_inertia) * scale
        )
    lo, hi = mesh.bounds
    a, b, c = hi - lo
    box = mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    return MassProps(mass, (lo + hi) / 2.0, box)


def combine(parts: list[MassProps]) -> MassProps:
    """Combine parts (all in the same frame) via the parallel-axis theorem."""
    total = sum(p.mass for p in parts)
    if total <= 0:
        raise ValueError("total mass must be positive")
    com = sum(p.mass * p.com for p in parts) / total
    inertia = np.zeros((3, 3))
    for p in parts:
        d = p.com - com
        inertia += p.inertia + p.mass * (d @ d * np.eye(3) - np.outer(d, d))
    return MassProps(total, com, inertia)


def _transform(props: MassProps, rot: np.ndarray, trans: np.ndarray) -> MassProps:
    return MassProps(props.mass, rot @ props.com + trans, rot @ props.inertia @ rot.T)


def link_mass_props(link: ET.Element, urdf_dir: Path) -> MassProps | None:
    """Mass properties of one Infinigen-exported link, from its visual meshes.

    The exporter appends one ``<inertial>`` right after each ``<visual>``, so the k-th
    inertial carries the mass of the k-th visual mesh.
    """
    visuals = link.findall("visual")
    inertials = link.findall("inertial")
    if not inertials:
        return None
    if len(visuals) != len(inertials):
        raise ValueError(
            f"link {link.get('name')}: {len(visuals)} visuals vs {len(inertials)} inertials; "
            "not an Infinigen-exported URDF?"
        )
    parts = []
    for visual, inertial in zip(visuals, inertials):
        mass = float(inertial.find("mass").get("value"))
        mesh_el = visual.find("geometry/mesh")
        origin = visual.find("origin")
        xyz = _floats(origin.get("xyz") if origin is not None else None)
        rpy = _floats(origin.get("rpy") if origin is not None else None)
        mesh = load_closed_mesh(urdf_dir / mesh_el.get("filename"))
        if mesh_el.get("scale"):
            mesh.apply_scale(_floats(mesh_el.get("scale")))
        parts.append(_transform(mesh_mass_props(mesh, mass), _rpy_matrix(rpy), xyz))
    return combine(parts)


def _inertial_element(props: MassProps) -> ET.Element:
    inertial = ET.Element("inertial")
    ET.SubElement(inertial, "origin", xyz=" ".join(repr(float(x)) for x in props.com), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=repr(float(props.mass)))
    i = props.inertia
    ET.SubElement(
        inertial,
        "inertia",
        ixx=repr(float(i[0, 0])),
        ixy=repr(float(i[0, 1])),
        ixz=repr(float(i[0, 2])),
        iyy=repr(float(i[1, 1])),
        iyz=repr(float(i[1, 2])),
        izz=repr(float(i[2, 2])),
    )
    return inertial


def fix_urdf_inertia(urdf_path: str | Path, out_path: str | Path | None = None) -> dict:
    """Rewrite every link's inertials in place (or to ``out_path``).

    Returns {link name: MassProps} for the links that were rewritten.
    """
    urdf_path = Path(urdf_path)
    tree = ET.parse(urdf_path)
    fixed = {}
    for link in tree.getroot().findall("link"):
        props = link_mass_props(link, urdf_path.parent)
        if props is None:
            continue
        old = link.findall("inertial")
        index = list(link).index(old[0])
        for el in old:
            link.remove(el)
        link.insert(index, _inertial_element(props))
        fixed[link.get("name")] = props
    ET.indent(tree, space="  ")
    tree.write(out_path or urdf_path, encoding="unicode", xml_declaration=True)
    return fixed


def read_inertials(urdf_path: str | Path) -> dict[str, MassProps]:
    """Parse the (single) inertial of each link; for checks and tests."""
    out = {}
    for link in ET.parse(urdf_path).getroot().findall("link"):
        els = link.findall("inertial")
        if not els:
            continue
        if len(els) > 1:
            raise ValueError(f"link {link.get('name')} has {len(els)} inertials")
        el = els[0]
        origin = el.find("origin")
        a = el.find("inertia").attrib
        inertia = np.array(
            [
                [a["ixx"], a["ixy"], a["ixz"]],
                [a["ixy"], a["iyy"], a["iyz"]],
                [a["ixz"], a["iyz"], a["izz"]],
            ],
            dtype=float,
        )
        out[link.get("name")] = MassProps(
            float(el.find("mass").get("value")),
            _floats(origin.get("xyz") if origin is not None else None),
            inertia,
        )
    return out
