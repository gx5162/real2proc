"""Large planes (floor, walls, ceiling) in a point cloud: sequential RANSAC, numpy only.

A plane is ``normal . x = offset`` with a unit normal. Distances and offsets are in
the units of the points (model units for VGGT output).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    normal: np.ndarray  # (3,) unit
    offset: float  # normal . x = offset
    num_inliers: int
    centroid: np.ndarray  # (3,) mean of the inliers

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance of (P, 3) points, positive on the normal's side."""
        return points @ self.normal - self.offset

    def flipped(self) -> Plane:
        return Plane(-self.normal, -self.offset, self.num_inliers, self.centroid)

    def to_dict(self) -> dict:
        return {
            "normal": self.normal.round(6).tolist(),
            "offset": round(float(self.offset), 6),
            "num_inliers": int(self.num_inliers),
            "centroid": self.centroid.round(6).tolist(),
        }


def fit_plane(points: np.ndarray) -> Plane:
    """Least-squares plane through (P >= 3, 3) points."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[-1]
    return Plane(n, float(n @ c), len(points), c)


def ransac_plane(
    points: np.ndarray, threshold: float, iterations: int, rng: np.random.Generator
) -> tuple[Plane | None, np.ndarray]:
    """Plane with the most points within ``threshold``, refit on its inliers.
    Returns (plane or None, inlier mask)."""
    n = len(points)
    if n < 3:
        return None, np.zeros(n, bool)
    best_count, best = 0, None
    samples = rng.integers(0, n, size=(iterations, 3))
    for i, j, k in samples:
        a, b, c = points[i], points[j], points[k]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm
        count = int((np.abs(points @ normal - normal @ a) < threshold).sum())
        if count > best_count:
            best_count, best = count, (normal, float(normal @ a))
    if best is None:
        return None, np.zeros(n, bool)
    inliers = np.abs(points @ best[0] - best[1]) < threshold
    for _ in range(2):  # refit on inliers, recollect
        plane = fit_plane(points[inliers])
        inliers = np.abs(plane.distance(points)) < threshold
    plane.num_inliers = int(inliers.sum())
    plane.centroid = points[inliers].mean(axis=0)
    return plane, inliers


def extract_planes(
    points: np.ndarray,
    threshold: float,
    min_inliers: int,
    max_planes: int = 8,
    iterations: int = 300,
    seed: int = 0,
) -> list[Plane]:
    """Up to ``max_planes`` planes, largest first: find the best plane, remove its
    inliers, repeat until a plane has fewer than ``min_inliers`` points."""
    rng = np.random.default_rng(seed)
    remaining = np.asarray(points, dtype=np.float64)
    planes = []
    while len(planes) < max_planes and len(remaining) >= min_inliers:
        plane, inliers = ransac_plane(remaining, threshold, iterations, rng)
        if plane is None or plane.num_inliers < min_inliers:
            break
        planes.append(plane)
        remaining = remaining[~inliers]
    return planes
