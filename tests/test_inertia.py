"""URDF inertia rewrite against closed-form solutions. No bpy needed."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from real2proc.io.urdf_inertia import _rpy_matrix, fix_urdf_inertia, read_inertials


def _box_inertia(m, a, b, c):
    return m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def _write_urdf(tmp_path, parts):
    """parts: [(mesh, mass, xyz, rpy)] as Infinigen writes them: visual then inertial."""
    (tmp_path / "assets").mkdir()
    robot = ET.Element("robot", name="object")
    link = ET.SubElement(robot, "link", name="link_0")
    for k, (mesh, mass, xyz, rpy) in enumerate(parts):
        fname = f"assets/part_{k}.obj"
        mesh.export(tmp_path / fname)
        visual = ET.SubElement(link, "visual")
        geom = ET.SubElement(visual, "geometry")
        ET.SubElement(geom, "mesh", filename=fname)
        ET.SubElement(visual, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))
        inertial = ET.SubElement(link, "inertial")  # deliberately wrong, like the exporter's
        ET.SubElement(inertial, "mass", value=str(mass))
        ET.SubElement(inertial, "inertia", ixx="1", ixy="0", ixz="0", iyy="1", iyz="0", izz="1")
        ET.SubElement(inertial, "origin", xyz="9 9 9")
    path = tmp_path / "object.urdf"
    ET.ElementTree(robot).write(path)
    return path


def test_single_box_with_offset_and_rotation(tmp_path):
    a, b, c, m = 0.4, 1.0, 0.05, 20.0
    xyz, rpy = np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, np.pi / 6])
    path = _write_urdf(tmp_path, [(trimesh.creation.box((a, b, c)), m, xyz, rpy)])
    fix_urdf_inertia(path)
    props = read_inertials(path)["link_0"]
    rot = _rpy_matrix(rpy)
    assert props.mass == pytest.approx(m)
    np.testing.assert_allclose(props.com, xyz, atol=1e-9)
    np.testing.assert_allclose(props.inertia, rot @ _box_inertia(m, a, b, c) @ rot.T, atol=1e-9)
    # the rotation makes ixy nonzero and negative products must survive (the exporter
    # clipped them to zero)
    assert props.inertia[0, 1] != pytest.approx(0.0)


def test_two_boxes_parallel_axis(tmp_path):
    box = trimesh.creation.box((0.1, 0.1, 0.1))
    path = _write_urdf(
        tmp_path, [(box, 1.0, (0, 0, 0), (0, 0, 0)), (box, 3.0, (1, 0, 0), (0, 0, 0))]
    )
    fix_urdf_inertia(path)
    props = read_inertials(path)["link_0"]
    assert props.mass == pytest.approx(4.0)
    np.testing.assert_allclose(props.com, [0.75, 0, 0], atol=1e-9)
    # each box about its own centre, plus m*d^2 off the x axis (d = 0.75 and 0.25)
    own = _box_inertia(1.0, 0.1, 0.1, 0.1) + _box_inertia(3.0, 0.1, 0.1, 0.1)
    shift = 1.0 * 0.75**2 + 3.0 * 0.25**2
    np.testing.assert_allclose(props.inertia, own + np.diag([0, shift, shift]), atol=1e-9)


def test_seam_split_obj_is_welded(tmp_path):
    """Infinigen's OBJs duplicate vertices along seams; volume must still be found."""
    box = trimesh.creation.box((0.2, 0.3, 0.4))
    split = trimesh.Trimesh(
        box.vertices[box.faces].reshape(-1, 3), np.arange(36).reshape(12, 3), process=False
    )
    assert not split.is_watertight
    path = _write_urdf(tmp_path, [(split, 2.0, (0, 0, 0), (0, 0, 0))])
    fix_urdf_inertia(path)
    props = read_inertials(path)["link_0"]
    np.testing.assert_allclose(props.inertia, _box_inertia(2.0, 0.2, 0.3, 0.4), atol=1e-9)


def test_open_mesh_falls_back_to_bounding_box(tmp_path):
    box = trimesh.creation.box((0.2, 0.3, 0.4))
    open_box = trimesh.Trimesh(box.vertices, box.faces[:-2])  # one side missing
    path = _write_urdf(tmp_path, [(open_box, 2.0, (0, 0, 0), (0, 0, 0))])
    fix_urdf_inertia(path)
    props = read_inertials(path)["link_0"]
    np.testing.assert_allclose(props.inertia, _box_inertia(2.0, 0.2, 0.3, 0.4), atol=1e-9)


def test_one_inertial_per_link(tmp_path):
    box = trimesh.creation.box((0.1, 0.1, 0.1))
    path = _write_urdf(tmp_path, [(box, 1.0, (0, 0, k), (0, 0, 0)) for k in range(3)])
    fix_urdf_inertia(path)
    link = ET.parse(path).getroot().find("link")
    assert len(link.findall("inertial")) == 1
    assert len(link.findall("visual")) == 3
