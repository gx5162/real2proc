"""Depth + cameras -> world points (numpy only). Conventions: real2proc.io.geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from real2proc.io.geometry import Geometry


def unproject_depth(
    depth: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray
) -> np.ndarray:
    """World point maps from z-depth.

    depth (N, H, W), intrinsics (N, 3, 3), extrinsics (N, 3, 4) world-to-camera
    -> (N, H, W, 3) float32 world coordinates.
    """
    _n, h, w = depth.shape
    v, u = np.meshgrid(
        np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij"
    )
    pix = np.stack([u, v, np.ones_like(u)], axis=-1)  # (H, W, 3)
    rays = np.einsum("nij,hwj->nhwi", np.linalg.inv(intrinsics.astype(np.float64)), pix)
    cam = rays * depth[..., None]  # (N, H, W, 3), camera frame, z = depth
    R = extrinsics[:, :, :3].astype(np.float64)
    t = extrinsics[:, :, 3].astype(np.float64)
    # x_world = R^T (x_cam - t)
    world = np.einsum("nji,nhwj->nhwi", R, cam - t[:, None, None, :])
    return world.astype(np.float32)


def project_points(points: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray):
    """Project (P, 3) world points into one camera -> (uv (P, 2), z (P,))."""
    cam = points @ extrinsics[:, :3].T + extrinsics[:, 3]
    z = cam[:, 2]
    uvw = cam @ intrinsics.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    return uv, z


def confidence_mask(geom: Geometry, keep: float = 0.5) -> np.ndarray:
    """(N, H, W) bool: valid depth and confidence in the top ``keep`` fraction of the scene."""
    valid = np.isfinite(geom.depth) & (geom.depth > 0)
    if keep >= 1.0:
        return valid
    thresh = np.quantile(geom.depth_conf[valid], 1.0 - keep)
    return valid & (geom.depth_conf >= thresh)


def point_cloud(
    geom: Geometry,
    images: np.ndarray | None = None,
    keep: float = 0.5,
    stride: int = 1,
    metric: bool = True,
):
    """Fused scene point cloud.

    images: optional (N, H, W, 3) uint8 keyframes for colors. ``keep`` is the
    fraction of pixels kept by confidence, ``stride`` subsamples pixels. Returns
    (points (P, 3) float32, colors (P, 3) uint8 or None).
    """
    g = geom.metric() if metric else geom
    pts = unproject_depth(g.depth, g.intrinsics, g.extrinsics)
    mask = confidence_mask(g, keep)
    if stride > 1:
        sub = np.zeros_like(mask)
        sub[:, ::stride, ::stride] = True
        mask &= sub
    colors = images[mask] if images is not None else None
    return pts[mask], colors


def save_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None):
    """Write a binary little-endian .ply point cloud (viewable in MeshLab / CloudCompare)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    data = np.empty(len(points), dtype=fields)
    data["x"], data["y"], data["z"] = points.T
    if colors is not None:
        data["red"], data["green"], data["blue"] = colors.T
    props = "".join(f"property {'float' if t == '<f4' else 'uchar'} {name}\n" for name, t in fields)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n{props}end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())


def load_ply(path: str | Path):
    """Read a .ply written by ``save_ply`` -> (points (P, 3) float32, colors (P, 3) uint8
    or None)."""
    with open(path, "rb") as f:
        header = []
        while (line := f.readline().decode().strip()) != "end_header":
            header.append(line)
        body = f.read()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: only binary little-endian .ply files are supported")
    count = next(int(h.split()[2]) for h in header if h.startswith("element vertex"))
    types = {"float": "<f4", "uchar": "u1"}
    props = [h.split() for h in header if h.startswith("property")]
    data = np.frombuffer(body, dtype=[(p[2], types[p[1]]) for p in props], count=count)
    points = np.stack([data["x"], data["y"], data["z"]], axis=1)
    names = data.dtype.names
    colors = np.stack([data[c] for c in ("red", "green", "blue")], 1) if "red" in names else None
    return points, colors
