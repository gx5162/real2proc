"""Small helpers shared across stages."""

from __future__ import annotations

from dataclasses import fields

import numpy as np


def strict_from_dict(cls, d: dict, what: str):
    """Build the config dataclass ``cls`` from ``d``; an unknown key (a typo in the YAML)
    raises instead of being ignored."""
    unknown = set(d) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {what} settings: {sorted(unknown)}")
    return cls(**d)


def rot_z(yaw: float, homogeneous: bool = False) -> np.ndarray:
    """Rotation by ``yaw`` radians about +z: (3, 3), or (4, 4) if ``homogeneous``."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if not homogeneous:
        return R
    T = np.eye(4)
    T[:3, :3] = R
    return T


def yaw_of(M: np.ndarray) -> float:
    """Yaw (radians) of the x axis of a rotation or affine matrix M."""
    return float(np.arctan2(M[1, 0], M[0, 0]))


def nearest(a, b) -> np.ndarray:
    """Distance from each point of ``a`` to its nearest point of ``b``."""
    from scipy.spatial import cKDTree

    return cKDTree(b).query(a, k=1)[0]


def chamfer(a, b) -> float:
    """Symmetric mean nearest-neighbour distance between two point sets."""
    return float((nearest(a, b).mean() + nearest(b, a).mean()) / 2)
