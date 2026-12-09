"""Doors and windows in the room's walls (numpy only).

Every stage B object found as a door or window is in a wall. In the upright frame
(metres, +z up, floor at z = 0), per object:

1. **Its wall.** The wall, seen or not, whose inside face is closest to the median of
   its points (in front of it or behind: through an open door or a window the scan
   sees the next room or the outside). No wall moves.
2. **Its extent.** Depth through glass and open doorways is unreliable, so the
   opening is measured on a plane: the object's mask pixels in every keyframe are cast
   as rays from the camera onto it, and the hits' percentiles along the wall and in z
   give start, end, bottom and top. The plane is the wall's face (points behind it
   are what is seen through the opening), or, for an object standing more than
   ``on_wall_tol`` in front of it (a wall the scan never saw is only a guess), the
   plane parallel to it through the object's points, so the opening is as wide and
   tall as the object; with too few rays, its points' extent. A door starts at the
   floor; the opening stays inside the wall.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from real2proc.io.geometry import Geometry
from real2proc.io.room import Opening, Room

KINDS = ("door", "window")


@dataclass
class Config:
    # the opening is measured on the wall's face unless the object's points (median)
    # stand more than this in front of it: then on the plane through them parallel to
    # the wall
    on_wall_tol: float = 0.15
    min_points: int = 50
    # cast every pixel_stride-th mask pixel (each way) as a ray
    pixel_stride: int = 2
    min_hits: int = 50
    # extent of the hits on the wall: these percentiles along it and in z
    low_percentile: float = 2.0
    high_percentile: float = 98.0
    # an opening is at least this wide and tall
    min_size: float = 0.2

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown opening settings: {sorted(unknown)}")
        return cls(**d)


def mask_rays(geom: Geometry, masks: np.ndarray, upright: np.ndarray, stride: int):
    """Rays through an object's mask pixels, in the upright frame: (origins (R, 3),
    directions (R, 3), keyframe index (R,)). ``masks`` is (N, H, W) bool, one per
    keyframe; pixel (u, v) is the ray through K^-1 [u, v, 1] (``unproject_depth``)."""
    A = upright[:3, :3]
    centres = geom.camera_centers().astype(np.float64) @ A.T + upright[:3, 3]
    origins, dirs, views = [], [], []
    for i in np.flatnonzero(masks.reshape(len(masks), -1).any(axis=1)):
        v, u = np.nonzero(masks[i][::stride, ::stride])
        pix = np.stack([u * stride, v * stride, np.ones_like(u)], axis=1).astype(np.float64)
        cam = pix @ np.linalg.inv(geom.intrinsics[i].astype(np.float64)).T
        world = cam @ geom.extrinsics[i, :, :3].astype(np.float64)  # R^T d
        dirs.append(world @ A.T)
        origins.append(np.repeat(centres[i][None], len(u), axis=0))
        views.append(np.full(len(u), i))
    if not dirs:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(origins), np.concatenate(dirs), np.concatenate(views)


def wall_distance(room: Room, side: str, points: np.ndarray) -> np.ndarray:
    """(P,) distance of upright points in front of the inside face of the wall on
    ``side`` (into the room); negative behind it."""
    axis = "xy".index(side[1])
    x = (points[:, :2] @ room.pose()[:2, :2])[:, axis]
    pos = room.wall(side).position
    return pos - x if side[0] == "+" else x - pos


def locate(
    room: Room,
    object_id: int,
    kind: str,
    points: np.ndarray,
    rays: tuple[np.ndarray, np.ndarray, np.ndarray],
    cfg: Config,
) -> tuple[Opening | None, str]:
    """(the opening in the closest wall, "") or (None, why not) for one door or window
    object, from its upright points and its mask rays (``mask_rays``)."""
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r} not in {KINDS}")
    if len(points) < cfg.min_points:
        return None, f"too few points ({len(points)})"
    dist = {w.side: float(np.median(wall_distance(room, w.side, points))) for w in room.walls}
    side = min(dist, key=lambda k: abs(dist[k]))
    axis, along_axis = "xy".index(side[1]), room.along(side)

    # the plane to measure on: the wall's face, or parallel to it through the object
    inward = np.zeros(3)
    inward[axis] = -1.0 if side[0] == "+" else 1.0
    n = room.pose()[:3, :3] @ inward  # scene frame, into the room
    depth = dist[side] if dist[side] > cfg.on_wall_tol else 0.0
    face = np.zeros(3)
    face[axis] = room.wall(side).position
    off = float(n @ (room.pose()[:3, :3] @ face)) + depth

    origins, dirs, views = rays
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (off - origins @ n) / (dirs @ n)
    ok = np.isfinite(t) & (t > 0)
    lo, hi = cfg.low_percentile, cfg.high_percentile
    if ok.sum() >= cfg.min_hits:
        hits = origins[ok] + t[ok, None] * dirs[ok]
        num_views = len(np.unique(views[ok]))
    else:  # too few rays: the points' own extent
        hits, num_views = points, 0
    along = (hits[:, :2] @ room.pose()[:2, :2])[:, along_axis]
    start, end = np.percentile(along, [lo, hi])
    bottom, top = np.percentile(hits[:, 2], [lo, hi])
    if kind == "door":
        bottom = 0.0
    start, end = max(start, room.lo[along_axis]), min(end, room.hi[along_axis])
    bottom, top = max(bottom, 0.0), min(top, room.height)
    if min(end - start, top - bottom) < cfg.min_size:
        return None, f"too small in wall {side} ({end - start:.2f} x {top - bottom:.2f} m)"
    opening = Opening(object_id, kind, side, float(start), float(end), float(bottom),
                      float(top), num_views, round(dist[side], 3))  # fmt: skip
    return opening, ""
