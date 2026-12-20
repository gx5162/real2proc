"""Upright oriented bounding box of an object's points (stage D, first guess).

Upright frame of ``geometry.scale.upright_transform``: metres, +z up, floor at z = 0. The
box only turns about z; its yaw minimises the area of a robust-percentile rectangle seen
from above. The yaw is known only up to a quarter turn and the box covers only what was
seen; ICP against the asset mesh (``placement.icp``) settles both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from real2proc.utils import rot_z


@dataclass
class Box:
    center: np.ndarray  # (3,) upright frame, metres
    yaw: float  # radians in [0, pi/2): box x axis = (cos yaw, sin yaw, 0)
    size: np.ndarray  # (3,) extent along the box x, y and world z
    on_floor: bool  # bottom touches the floor (then center[2] == size[2] / 2)
    num_points: int  # points left after outlier removal

    @property
    def bottom(self) -> float:
        return float(self.center[2] - self.size[2] / 2)

    def axes(self) -> np.ndarray:
        """(3, 3) rows: the box's x, y and z axes in the upright frame."""
        return rot_z(self.yaw).T

    def to_dict(self) -> dict:
        return {
            "center": [round(float(v), 5) for v in self.center],
            "yaw_deg": round(float(np.degrees(self.yaw)), 3),
            "size": [round(float(v), 5) for v in self.size],
            "on_floor": bool(self.on_floor),
            "num_points": int(self.num_points),
        }


def remove_outliers(points: np.ndarray, neighbours: int = 8, max_std: float = 3.0) -> np.ndarray:
    """Drop isolated points (mask-edge depth noise, flying pixels): those whose mean
    distance to their ``neighbours`` nearest points is more than ``max_std`` robust
    standard deviations above the median."""
    from scipy.spatial import cKDTree

    if len(points) <= neighbours + 1:
        return points
    d, _ = cKDTree(points).query(points, k=neighbours + 1)
    mean = d[:, 1:].mean(axis=1)
    med = np.median(mean)
    mad = 1.4826 * np.median(np.abs(mean - med)) + 1e-12
    return points[mean <= med + max_std * mad]


def _extent(xy: np.ndarray, yaw: float, lo: float, hi: float):
    c, s = np.cos(yaw), np.sin(yaw)
    u = xy @ np.array([c, s])
    v = xy @ np.array([-s, c])
    (u0, u1), (v0, v1) = np.percentile(u, [lo, hi]), np.percentile(v, [lo, hi])
    return (u1 - u0) * (v1 - v0), (u0, u1), (v0, v1)


def fit_box(
    points: np.ndarray,
    floor_known: bool = True,
    floor_tol: float = 0.08,
    percentile: float = 1.0,
    yaw_step_deg: float = 1.0,
    neighbours: int = 8,
    max_std: float = 3.0,
) -> Box:
    """Upright box around ``points`` (N, 3) in the upright frame. ``percentile`` of the
    points may lie outside the box on each side. An object whose bottom is within
    ``floor_tol`` metres of the floor (z = 0) is put on it: its box reaches down to 0."""
    pts = remove_outliers(np.asarray(points, dtype=np.float64), neighbours, max_std)
    if len(pts) < 10:
        raise ValueError(f"too few points for a box ({len(pts)})")
    lo, hi = percentile, 100.0 - percentile
    xy = pts[:, :2]

    # coarse grid over a quarter turn, then refine around the best
    step = np.radians(yaw_step_deg)
    grid = np.arange(0.0, np.pi / 2, step)
    best = min(grid, key=lambda a: _extent(xy, a, lo, hi)[0])
    fine = best + np.linspace(-step, step, 21)
    yaw = float(min(fine, key=lambda a: _extent(xy, a, lo, hi)[0]) % (np.pi / 2))
    _, (u0, u1), (v0, v1) = _extent(xy, yaw, lo, hi)

    z0, z1 = np.percentile(pts[:, 2], [lo, hi])
    # on the floor: reaches down to it (or a little through: depth noise) and rises above;
    # an object wholly below the floor is a reconstruction error and keeps its extent
    on_floor = bool(floor_known and z0 <= floor_tol and z1 > floor_tol)
    if on_floor:
        z0 = 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    center = np.array([c * uc - s * vc, s * uc + c * vc, (z0 + z1) / 2])
    size = np.array([u1 - u0, v1 - v0, z1 - z0])
    return Box(center, yaw, size, on_floor, len(pts))
